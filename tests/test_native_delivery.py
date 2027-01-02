"""Current-run native file delivery through the shared Live entry point, without a provider or desktop."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import replace
from functools import wraps
from pathlib import Path

import pytest
from test_native_slow_brain_integration import _ScriptedClient, _tc

from freefall.config import Config
from freefall.live.qwen_direct import QwenDirectLiveAgent
from freefall.providers.tool_stream import TextDelta, TurnDone
from freefall.server.session import Session
from freefall.stardive.adapters.qwen_realtime import QwenRealtimeAdapter
from freefall.stardive.agent_os import delivery_identity
from freefall.stardive.agent_os.conversation import ConversationCoordinator
from freefall.stardive.agent_os.revision_delta import RevisionDeltaEngine
from freefall.stardive.engines.native.engine import NativeSlowBrainEngine

_FIXTURE = Path(__file__).resolve().parents[1] / "protocol/client-contract/native_delivery_cases.json"
_CONTRACT = json.loads(_FIXTURE.read_text("utf-8"))
_CASES = _CONTRACT["cases"]
_GOAL = "请生成两份 CSV 文件，分别命名为“甲店.csv”和“乙店.csv”。"
_BOTH = ["甲店.csv", "乙店.csv"]
_DATA = "分组,数量\n样本,17\n"


class _NoDesktop:
    async def send(self, raw):
        assert json.loads(raw)["type"] not in {"computer.commands", "frame.request", "confirm.request"}


def _writes(paths, *, register=True):
    calls = []
    for index, path in enumerate(paths):
        data = "<html><body>样本</body></html>" if path.endswith(".html") else _DATA
        calls.append(_tc(f"write-{index}", "workspace_write", {"path": path, "content": data}))
        if register:
            calls.append(_tc(f"check-{index}", "artifact_register", {"path": path}))
    return calls


async def _deliver(
    root,
    calls,
    *,
    goal=_GOAL,
    final=None,
    before_stop=None,
    memory=None,
    readonly=False,
    after_delivery=None,
    mirror=True,
):
    cfg = Config(provider="raixis:doubao-seed-2-2-turbo", data_dir=str(root / "data"))
    session = Session(cfg)
    session.ws = _NoDesktop()
    if memory is not None:
        session._client_memory_enabled = memory
    agent = QwenDirectLiveAgent(
        session, adapter=QwenRealtimeAdapter(api_key="offline", hosted_session="offline"), db_path=":memory:"
    )
    visible = root / "visible"
    if mirror:
        agent._codex_visible_output_dir = visible
    else:
        agent._resolve_codex_visible_output_dir = lambda ws_root: (None, "")
    store = session.agent_os_store
    prior = []
    receipts = []

    class ObservedEngine(NativeSlowBrainEngine):
        # A private task releases its transient store before the outer caller
        # resumes. Capture the receipt while its actual store is still valid.
        @wraps(NativeSlowBrainEngine.start_task)
        async def start_task(self, *args, **kwargs):
            result = await super().start_task(*args, **kwargs)
            owner = self.store
            (task,) = owner.list_tasks()
            run = owner.get_engine_run(result.run_id)
            artifacts = owner.list_artifacts(latest_only=False)
            assert len(owner.list_events(kinds=("artifact_registered",))) == len(artifacts)
            if not artifacts:
                assert not self.coord.focus_artifact_ref
                assert not owner.list_events(kinds=("assistant_reply",))
            receipts.append((task, run, artifacts, owner is store))
            return result

    class Client(_ScriptedClient):
        async def stream_turn(self, *args, **kwargs):
            if len(self.calls) == 1:
                (handle,) = engine._active_runs.values()
                owner = handle.tool_ctx.coordinator.store
                prior.extend(owner.list_artifacts(latest_only=False))
                assert not owner.list_recent_artifact_snapshots() and not owner.list_revision_deltas()
                if before_stop:
                    before_stop(engine, session)
            async for event in super().stream_turn(*args, **kwargs):
                yield event

    turns = [[*calls, TurnDone("tool_calls")]] if calls else []
    client = Client(turns + [[TextDelta("整理完毕。"), TurnDone("stop")] if final is None else final])
    engine = ObservedEngine(session.coordinator, config=cfg, model_client=client)
    session.slow_brain_engine = session.slow_brain_host.engine = engine
    try:
        reply, status = await agent._try_codex_slow_brain(
            goal, authority=agent._capture_authority(), text_input=True, readonly=readonly
        )
        if readonly:
            assert (reply, status) == (None, "none")
            assert not client.calls and not store.list_tasks() and not visible.exists()
            return
        assert len(client.calls) == len(turns) + 1
        assert not engine._active_runs
        assert not prior
        ((task, run, artifacts, shared),) = receipts
        if not shared:
            assert memory is False and not store.list_tasks() and not store.list_artifacts()
            assert not store.list_events(kinds=("artifact_registered", "assistant_reply"))
        if run is not None:
            assert run.run_id == client.calls[-1]["routing_hint"].run_id
        copies = {f.name: f.read_bytes() for f in visible.iterdir()} if visible.exists() else {}
        for art in artifacts:
            path = Path(art.location)
            assert path.resolve().is_relative_to(root.resolve())
            assert art.artifact_type == path.suffix[1:].lower()
            assert art.content_hash == hashlib.sha256(path.read_bytes()).hexdigest()
        if after_delivery:
            await after_delivery(session, artifacts)
        return status, reply, task, run, artifacts, copies
    finally:
        await agent.close()
        store.close()


@pytest.mark.parametrize("case", _CASES, ids=[f"file-{i}" for i in range(len(_CASES))])
@pytest.mark.parametrize("explicit", [False, True])
def test_native_delivery_contract(tmp_path, case, explicit):
    result = asyncio.run(_deliver(tmp_path, _writes(case["files"], register=explicit), goal=case["goal"]))
    status, reply, task, run, artifacts, copies = result
    assert task.status == run.status
    if "missing" in case:
        assert (status, task.status, task.evidence_state.value) == ("incomplete", "incomplete", "unknown")
        assert case["missing"] in reply.lower()
        assert not copies and not artifacts
        assert "整理完毕" not in reply
    else:
        assert (status, task.status, task.evidence_state.value) == ("done", "completed", "verified")
        assert sorted(copies) == sorted(case["deliver"]) == sorted(Path(a.location).name for a in artifacts)
        for name, data in copies.items():
            assert name in reply
            assert data == Path(next(a.location for a in artifacts if Path(a.location).name == name)).read_bytes()


@pytest.mark.parametrize("final", [[], [TextDelta("已完成。")], [TurnDone("tool_calls")], [TurnDone("refused")]])
def test_no_terminal_success_cannot_publish_a_batch(tmp_path, final):
    status, _, task, run, artifacts, copies = asyncio.run(_deliver(tmp_path, _writes(_BOTH), final=final))
    assert status == "incomplete" and task.status == run.status != "completed"
    assert not copies and not artifacts


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("reason", ["stop", "length"])
def test_files_without_closing_text_and_truncated_note(tmp_path, explicit, reason):
    final = [TurnDone("stop")] if reason == "stop" else [TextDelta("说明开头"), TurnDone("length")]
    result = asyncio.run(_deliver(tmp_path, _writes(_BOTH, register=explicit), final=final, memory=False))
    status, reply, task, run, artifacts, copies = result
    assert len(artifacts) == 2 and set(copies) == set(_BOTH)
    assert all(name in reply for name in _BOTH)
    assert task.status == run.status
    if reason == "stop":
        assert (status, task.status) == ("done", "completed")
    else:
        assert (status, task.status) == ("incomplete", "incomplete")
        assert "说明" in reply and "中断" in reply


def test_rewritten_unregistered_version_is_not_delivered(tmp_path):
    writes = _writes(_BOTH) + [_tc("revise", "workspace_write", {"path": _BOTH[0], "content": "新版本"})]
    status, reply, task, run, artifacts, copies = asyncio.run(_deliver(tmp_path, writes))
    assert status == task.status == run.status == "incomplete"
    assert _BOTH[0] in reply and not artifacts and not copies


def test_explicit_registration_takes_priority_and_preserves_names(tmp_path):
    visible = tmp_path / "visible"
    visible.mkdir()
    (visible / _BOTH[0]).write_bytes(b"prior")
    calls = _writes(_BOTH) + _writes(["记录.csv", "细节.md"], register=False)
    status, reply, _, _, artifacts, copies = asyncio.run(_deliver(tmp_path, calls))
    assert status == "done" and len(artifacts) == 2
    assert copies == {"甲店.csv": b"prior", "甲店_2.csv": _DATA.encode(), "乙店.csv": _DATA.encode()}
    assert "甲店_2.csv" in reply
    status, reply, _, _, artifacts, copies = asyncio.run(
        _deliver(tmp_path / "one", _writes(_BOTH[:1]) + _writes(_BOTH[1:], register=False))
    )
    assert status == "incomplete" and "乙店.csv" in reply and not artifacts and not copies


def test_unstarted_readonly_cancelled_and_superseded(tmp_path):
    asyncio.run(_deliver(tmp_path / "readonly", _writes(_BOTH), readonly=True))
    result = asyncio.run(_deliver(tmp_path / "cancelled", _writes(_BOTH), final=[TurnDone("cancelled")]))
    status, _, task, run, artifacts, copies = result
    assert status == "cancelled" and task.status == run.status == "interrupted"
    assert not copies and not artifacts

    def replace_owner(engine, session):
        (owner,) = engine.store.list_tasks()
        engine.store.upsert_task(replace(owner, run_id="successor", status="queued"))

    result = asyncio.run(_deliver(tmp_path / "superseded", _writes(_BOTH), before_stop=replace_owner))
    status, _, task, _, artifacts, copies = result
    assert status == "cancelled" and task.run_id == "successor" and task.status == "queued"
    assert not copies and not artifacts


@pytest.mark.parametrize("fail", ["artifact", "event", "task", "checkpoint"])
def test_batch_rollback_preserves_prior_files(tmp_path, monkeypatch, fail):
    visible = tmp_path / "visible"
    visible.mkdir()
    (visible / "甲店.csv").write_bytes(b"prior")

    def inject(engine, session):
        store = engine.store
        if fail in ("artifact", "event"):
            method = "register_artifact" if fail == "artifact" else "append_event"
            original = getattr(store, method)
            count = 0

            def decline_second(*args, **kwargs):
                nonlocal count
                count += 1
                if count == 2:
                    return None
                return original(*args, **kwargs)

            monkeypatch.setattr(store, method, decline_second)
        else:
            method = "upsert_task" if fail == "task" else "save_engine_run"
            original = getattr(store, method)

            def stop_publication(item, **kwargs):
                if item.status == "completed":
                    raise OSError("synthetic interruption")
                return original(item, **kwargs)

            monkeypatch.setattr(store, method, stop_publication)

    result = asyncio.run(_deliver(tmp_path, _writes(_BOTH), before_stop=inject))
    status, _, task, run, artifacts, copies = result
    assert status == task.status == run.status == "incomplete"
    assert not artifacts and copies == {"甲店.csv": b"prior"}


@pytest.mark.parametrize("platform", ["macos", "windows"])
@pytest.mark.parametrize("entry", ["text", "live", "late_transcript"])
def test_missing_delivery_emits_one_notice_without_replay(tmp_path, monkeypatch, platform, entry):
    import brain_host
    from test_qwen_live_text_input import _make_session, _StubAdapter
    from test_self_quit import _make_native_turn

    async def run():
        brain_host.as_brain_host(monkeypatch, platform)
        session, ws = _make_session(monkeypatch, mode="background")
        session.platform = platform
        session.cfg.data_dir = str(tmp_path / "data")
        adapter = _StubAdapter([])
        agent = QwenDirectLiveAgent(session, adapter=adapter, db_path=":memory:", max_steps=2)
        if entry == "text":
            session._qwen_text_agent = agent
        agent._codex_visible_output_dir = tmp_path / "visible"
        client = _ScriptedClient(
            [
                [*_writes(_BOTH[:1]), TurnDone("tool_calls")],
                [TextDelta("全部交齐。"), TurnDone("stop")],
            ]
        )
        session.slow_brain_engine = session.slow_brain_host.engine = NativeSlowBrainEngine(
            session.coordinator, config=session.cfg, model_client=client
        )
        try:
            if entry == "late_transcript":
                turn = _make_native_turn(
                    agent, deltas=("done 全部交齐。\n",), on_before_deltas=lambda t: setattr(t, "transcript", _GOAL)
                )
                turn.raw_frame = session.ring.newest()
                await agent._run_utterance(bytes(3200), prestreamed_audio=True, native_vad_turn=turn)
                assert turn.reply_emitted
            else:
                await agent.run_text_once(_GOAL)
            assert len(client.calls) == 2 and not adapter.turn_texts
            notices = [
                m for m in ws.messages if "乙店.csv" in m.get("data", {}).get("text", "") or m["type"] == "error"
            ]
            (notice,) = [m for m in notices if m.get("data", {}).get("role") != "user"]
            if entry == "text":
                assert notice["type"] == "error" and notice["data"]["terminal"]
                assert "乙店.csv" in notice["data"]["message"]
            else:
                assert notice["type"] == "live.transcript" and not notice["data"]["final"]
            assert not [m for m in ws.messages if m["type"] in ("say", "computer.commands")]
            assert not session.agent_os_store.list_artifacts()
            assert not agent.context.dialogue_history
            if agent.context.primary_goal is not None:
                assert agent.context.primary_goal.status == "incomplete"
        finally:
            await session.close()

    asyncio.run(run())


@pytest.mark.parametrize("reason", ["matter", "share", "stop", "replacement", "revision", "revoked"])
def test_recheck_owner_after_registration_before_publication(tmp_path, reason):
    def change(engine, session):
        (owner,) = engine.store.list_tasks()
        if reason == "matter":
            session.coordinator.set_current_matter("elsewhere")
        elif reason == "share":
            session._frame_generation += 1
        elif reason == "stop":
            session.stopping = True
        elif reason == "replacement":
            session._active_slow_brain_task = replace(owner, run_id="other")
        elif reason == "revision":
            engine.store.upsert_task(replace(owner, revision=owner.revision + 1))
        else:
            engine.store.save_engine_run(replace(engine.store.get_engine_run(owner.run_id), revoked=True))

    status, _, _, _, artifacts, copies = asyncio.run(_deliver(tmp_path, _writes(_BOTH), before_stop=change))
    assert status == "cancelled" and not artifacts and not copies


@pytest.mark.parametrize("when", ["source", "copy", "write", "replace"])
def test_visible_copy_rollback_only_with_unchanged_identity_and_bytes(tmp_path, monkeypatch, when):
    import shutil

    original = shutil.copy2
    visible = tmp_path / "visible"
    first = visible / _BOTH[0]

    def changed(src, dest, **kwargs):
        if Path(src).name == _BOTH[1]:
            if when == "write":
                raise OSError("synthetic copy failure")
            if when == "copy":
                first.write_bytes(b"edited by owner")
            if when == "replace":
                substitute = tmp_path / "other"
                substitute.write_bytes(_DATA.encode())
                substitute.replace(first)
                raise OSError("synthetic copy failure")
            if when == "source":
                (src.parent / _BOTH[0]).write_bytes(b"changed")
        return original(src, dest, **kwargs)

    monkeypatch.setattr(shutil, "copy2", changed)
    status, _, task, run, artifacts, copies = asyncio.run(_deliver(tmp_path, _writes(_BOTH)))
    assert status == task.status == run.status == "incomplete" and not artifacts
    if when == "copy":
        assert copies == {_BOTH[0]: b"edited by owner"}
    elif when == "replace":
        assert copies == {_BOTH[0]: _DATA.encode()}
    else:
        assert not copies


@pytest.mark.parametrize(
    "goal,expected",
    [
        ("请给甲店和乙店各生成一份 CSV 文件。", ("csv", 2, (), ("甲店", "乙店"))),
        ("按甲店、乙店分别生成 CSV 文件。", ("csv", 2, (), ("甲店", "乙店"))),
        ("请生成两份 CSV 文件，按甲店和乙店分别保存。", ("csv", 2, (), ("甲店", "乙店"))),
        ("生成 CSV 文件，分别命名为甲店.csv和乙店.csv。", ("csv", 2, tuple(_BOTH), ())),
        ("生成一个 CSV 文件，数据来自“输入.xlsx”。", ("csv", 1, (), ())),
        ("请生成一份 CSV，不要生成其他文件。", ("csv", 1, (), ())),
        ("请交付一份 Excel，不要给 CSV。", ("xlsx", 1, (), ())),
        ("帮我生成一份有两个工作表的 Excel 工作簿。", ("xlsx", 1, (), ())),
        ("请生成一份库存表.xlsx，不要发送给任何人", ("xlsx", 1, ("库存表.xlsx",), ())),
        ("请生成一份文件，命名为一份库存表.xlsx", ("xlsx", 1, ("一份库存表.xlsx",), ())),
        ("请生成“一份库存表.xlsx”", ("xlsx", 1, ("一份库存表.xlsx",), ())),
        ("请生成一份“分别为东区.csv”", ("csv", 1, ("分别为东区.csv",), ())),
        ("东区和西区各交一份 CSV", ("csv", 2, (), ("东区", "西区"))),
        ("Create an Excel file. Do not send it.", ("xlsx", 1, (), ())),
        ("Create a CSV file named head.csv. Don't upload the file.", ("csv", 1, ("head.csv",), ())),
        ("Generate two independent CSV files.", ("csv", 2, (), ())),
        ("Create a CSV file named report.final.csv.", ("csv", 1, ("report.final.csv",), ())),
    ],
)
def test_output_requests_avoid_input_and_sheet_counts(goal, expected):
    from freefall.stardive.engines.native.outputs import output_targets

    (target,) = output_targets(goal)
    assert (target.formats[0], target.count, target.names, target.subjects) == expected


@pytest.mark.parametrize(
    "goal",
    [
        "如何制作 PPT",
        "生成 Markdown 文本，不要写文件",
        "帮我做一份 PPT 讲稿",
        "写一份使用 Excel 的操作指南",
        "生成一个导出 CSV 的 Python 脚本",
        "不要提交 CSV",
        "如何让东区和西区各交一份 CSV",
        "Do not create an Excel file.",
        "Don't generate a CSV file.",
        "Do not send or create an Excel file.",
        "Write a Markdown guide. Do not create a file.",
    ],
)
def test_mentioning_format_does_not_require_a_file(goal):
    from freefall.stardive.engines.native.outputs import output_targets

    assert not output_targets(goal)


def test_registration_declared_type_cannot_override_actual_file(tmp_path):
    calls = _writes(["货品.csv"], register=False) + [
        _tc("register", "artifact_register", {"path": "货品.csv", "artifact_type": "xlsx"})
    ]
    result = asyncio.run(_deliver(tmp_path, calls, goal="请生成一份货品清单 Excel 工作簿。"))
    status, reply, _, _, artifacts, copies = result
    assert status == "incomplete" and "xlsx" in reply and not copies and not artifacts


def test_reject_binary_renamed_as_csv(tmp_path):
    from test_document_evidence import _make_xlsx

    def place_wrong_file(engine, session):
        (handle,) = engine._active_runs.values()
        _make_xlsx(handle.tool_ctx.workdir / "货品.csv", sheet_rows='<row r="1"><c r="A1"><v>12</v></c></row>')

    calls = [_tc("list", "workspace_list", {"path": "."})]
    result = asyncio.run(_deliver(tmp_path, calls, goal="请生成一份货品清单 CSV 文件。", before_stop=place_wrong_file))
    status, reply, _, _, artifacts, copies = result
    assert status == "incomplete" and "csv" in reply and not copies and not artifacts


@pytest.mark.parametrize("change", ["source", "copy", "parent_link", "parent_link_error"])
def test_late_file_change_during_registration_rolls_back(tmp_path, monkeypatch, change):
    def inject(engine, session):
        original = engine.store.register_artifact

        def register(**kwargs):
            art = original(**kwargs)
            if Path(art.location).name == _BOTH[0]:
                if change.startswith("parent_link"):
                    visible = tmp_path / "visible"
                    moved = visible.rename(tmp_path / "moved")
                    visible.symlink_to(moved, target_is_directory=True)
                    if change == "parent_link_error":
                        raise OSError("synthetic registration failure")
                else:
                    path = Path(art.location) if change == "source" else tmp_path / "visible" / _BOTH[0]
                    path.write_bytes(b"newer")
            return art

        monkeypatch.setattr(engine.store, "register_artifact", register)

    result = asyncio.run(_deliver(tmp_path, _writes(_BOTH), before_stop=inject))
    status, _, task, run, artifacts, copies = result
    assert status == task.status == run.status == "incomplete"
    assert not artifacts
    if change.startswith("parent_link"):
        assert copies == {name: _DATA.encode() for name in _BOTH}
        assert all((tmp_path / "moved" / name).is_file() for name in _BOTH)
    else:
        assert copies == ({_BOTH[0]: b"newer"} if change == "copy" else {})


@pytest.mark.parametrize(
    "goal,counts",
    [
        ("帮我把项目总结导出为 PDF 和 Word 两份文件", (1, 1)),
        ("帮我把项目总结导出为 PDF 和 Word 各两份文件", (2, 2)),
        ("帮我把项目总结导出为 PDF 一份和 Word 两份文件", (1, 2)),
        ("请生成一份 PDF 和两份 Word 文件", (1, 2)),
    ],
)
def test_mixed_format_total_and_per_format_quantities(goal, counts):
    from freefall.stardive.engines.native.outputs import output_targets

    targets = output_targets(goal)
    assert [item.formats[0] for item in targets] == ["pdf", "docx"]
    assert tuple(item.count for item in targets) == counts


def test_explicit_stem_and_mixed_format_count(tmp_path):
    from freefall.stardive.engines.native.outputs import output_targets

    (excel, word) = output_targets("请生成两份文件：一个 Excel，另一个 Word。")
    assert excel.count == word.count == 1
    result = asyncio.run(_deliver(tmp_path, _writes(["库存.csv"]), goal="请生成 CSV 文件，命名为“销售清单”。"))
    status, reply, _, _, artifacts, copies = result
    assert status == "incomplete" and "销售清单" in reply and not artifacts and not copies


def test_extension_alias_cannot_substitute_for_checked_document(tmp_path):
    result = asyncio.run(_deliver(tmp_path, _writes(["货品.excel"]), goal="请生成一份货品清单 Excel 工作簿。"))
    status, reply, _, _, artifacts, copies = result
    assert status == "incomplete" and "xlsx" in reply and not artifacts and not copies


def _after_commit(monkeypatch, callback):
    # Learning may use its own transaction. Observe the gap between the
    # original transaction's commit and the first attempted revision.
    original = ConversationCoordinator.artifact_batch

    @contextmanager
    def observe(self, task, candidates):
        with original(self, task, candidates) as registered:
            yield registered
        if registered:
            store = self.store
            assert not store.db.in_transaction
            saved = store.get_task(task.task_id)
            assert saved.status == store.get_engine_run(saved.run_id).status
            assert set(store.list_artifacts(latest_only=False)) == set(registered)
            assert len(store.list_events(kinds=("artifact_registered",))) == len(registered)
            assert not store.list_recent_artifact_snapshots()
            callback(store, saved, registered)

    monkeypatch.setattr(ConversationCoordinator, "artifact_batch", observe)


@pytest.fixture
def identifiable_files(tmp_path, monkeypatch):
    # Some CI filesystems lack birthtime. Exercise the successful path with
    # synthetic creation metadata there, and the fail-closed path separately.
    if not hasattr(tmp_path.stat(), "st_birthtime") and not hasattr(tmp_path.stat(), "st_file_attributes"):
        from types import SimpleNamespace

        original = delivery_identity._identity

        def with_creation_time(info):
            return original(SimpleNamespace(st_dev=info.st_dev, st_ino=info.st_ino, st_birthtime_ns=123))

        monkeypatch.setattr(delivery_identity, "_identity", with_creation_time)


@pytest.mark.usefixtures("identifiable_files")
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("reason", ["stop", "length"])
def test_revision_uses_only_committed_final_files(tmp_path, monkeypatch, explicit, mirror, reason):
    visible = tmp_path / "visible"
    visible.mkdir()
    prior = visible / _BOTH[0]
    prior.write_bytes(b"unchanged")
    observed = []
    original = RevisionDeltaEngine.on_artifact_registered

    committed = []

    def watch(self, **kwargs):
        observed.append((kwargs["artifact"].ref, tuple(committed)))
        return original(self, **kwargs)

    _after_commit(monkeypatch, lambda store, task, items: committed.append((task.status, len(items))))
    monkeypatch.setattr(RevisionDeltaEngine, "on_artifact_registered", watch)

    async def verify(session, artifacts):
        store = session.agent_os_store
        snapshots = store.list_recent_artifact_snapshots()
        origin = {Path(a.location) for a in artifacts}
        delivered = {visible / "甲店_2.csv", visible / "乙店.csv"} if mirror else origin
        assert len(snapshots) == len(origin) == 2
        assert {Path(s.location) for s in snapshots} == delivered
        assert {s.ref: s.content_hash for s in snapshots} == {a.ref: a.content_hash for a in artifacts}
        assert all(a.location == store.get_artifact(a.artifact_id).location for a in artifacts)
        assert prior.read_bytes() == b"unchanged"
        assert not store.list_revision_deltas()
        scan = session.consolidator_scheduler.run_once
        assert await scan() == 0
        if mirror:
            for path in origin:
                path.write_bytes(b"source,1\nsource,2\n")
            assert await scan() == 0
        for path in delivered:
            path.write_bytes(b"new,3\nnew,4\nnew,5\n")
        assert await scan() == 2
        assert await scan() == 0
        assert {d.artifact_id for d in store.list_revision_deltas()} == {s.artifact_id for s in snapshots}

    calls = _writes([_BOTH[0], *_BOTH, "工作材料.md"], register=explicit)
    final = [TurnDone(reason)]
    result = asyncio.run(_deliver(tmp_path, calls, memory=True, after_delivery=verify, final=final, mirror=mirror))
    expected = "completed" if reason == "stop" else "incomplete"
    assert result[2].status == expected
    assert sorted(observed) == sorted((art.ref, ((expected, 2),)) for art in result[4])


@pytest.mark.parametrize("scenario", ["missing", "cancel", "successor", "disabled", "default", "rollback", "stop"])
def test_no_learning_on_unfinished_or_private_delivery(tmp_path, monkeypatch, scenario):
    observed = []
    original = RevisionDeltaEngine.on_artifact_registered

    def watch(self, **kwargs):
        observed.append(True)
        return original(self, **kwargs)

    monkeypatch.setattr(RevisionDeltaEngine, "on_artifact_registered", watch)

    def change(engine, session):
        if scenario == "rollback":
            monkeypatch.setattr(engine.store, "register_artifact", lambda **kwargs: None)
        elif scenario == "successor":
            (task,) = engine.store.list_tasks()
            engine.store.upsert_task(replace(task, run_id="new", status="queued"))
        elif scenario == "stop":
            session.stopping = True

    async def verify(session, artifacts):
        store = session.agent_os_store
        assert not store.list_recent_artifact_snapshots()
        assert not store.list_revision_deltas() and not store.list_skill_playbooks()
        assert bool(artifacts) is (scenario in ("disabled", "default"))

    memory = {"disabled": False, "default": None}.get(scenario, True)
    calls = _writes(_BOTH[:1] if scenario == "missing" else _BOTH)
    final = [TurnDone("cancelled")] if scenario == "cancel" else None
    asyncio.run(_deliver(tmp_path, calls, before_stop=change, after_delivery=verify, memory=memory, final=final))
    assert not observed


@pytest.mark.usefixtures("identifiable_files")
def test_learning_failure_never_replays_or_withdraws_delivery(tmp_path, monkeypatch):
    attempts = []
    original = RevisionDeltaEngine.on_artifact_registered

    def fail_first(self, **kwargs):
        attempts.append(kwargs["artifact"].ref)
        if len(attempts) == 1:
            raise OSError("synthetic learning failure")
        return original(self, **kwargs)

    monkeypatch.setattr(RevisionDeltaEngine, "on_artifact_registered", fail_first)

    async def verify(session, artifacts):
        (snap,) = session.agent_os_store.list_recent_artifact_snapshots()
        assert snap.ref == attempts[1] and len(set(attempts)) == len(attempts) == 2

    status, _, task, run, artifacts, copies = asyncio.run(
        _deliver(tmp_path, _writes(_BOTH), memory=True, after_delivery=verify)
    )
    assert status == "done" and task.status == run.status == "completed"
    assert len(artifacts) == len(copies) == 2


@pytest.mark.usefixtures("identifiable_files")
@pytest.mark.parametrize("change", _CONTRACT["unverified_revision_sources"])
def test_cannot_follow_an_unverified_revision_source(tmp_path, monkeypatch, change):
    async def verify(session, artifacts):
        store = session.agent_os_store
        (snap,) = store.list_recent_artifact_snapshots()
        published = Path(snap.location)
        assert published == tmp_path / "visible" / "草稿.csv"
        original = published.read_bytes()
        artifact = artifacts[0]
        assert Path(artifact.location) != published
        moved = tmp_path / "moved"
        if change == "renamed":
            published.rename(moved)
        elif change == "replaced":
            moved.write_bytes(original)
            moved.replace(published)
        elif change == "symlink":
            published.rename(moved)
            published.symlink_to(moved)
        elif change == "parent_symlink":
            published.parent.rename(moved)
            published.parent.symlink_to(moved, target_is_directory=True)
        elif change == "parent_replaced":
            published.parent.rename(moved)
            published.parent.mkdir()
            (moved / published.name).rename(published)
        elif change == "extra_link":
            moved.hardlink_to(published)
        elif change == "missing_identity":
            snap = replace(snap, metrics={"native_delivery": True})
        elif change == "bad_marker":
            snap = replace(snap, metrics=dict(snap.metrics, native_delivery=False))
        elif change == "changed_location":
            snap = replace(snap, location=artifact.location)
        else:
            raise AssertionError(change)
        if change != "renamed":
            published.write_bytes(b"changed,77\nnew,22\n")
        scanner = RevisionDeltaEngine(store)
        with monkeypatch.context() as block:

            def unexpected(*args, **kwargs):
                pytest.fail("The scanner must not open a file or search for the missing delivery")

            for method in ("open", "glob", "rglob", "iterdir"):
                block.setattr(Path, method, unexpected)
            block.setattr(os, "open", unexpected)
            assert scanner.scan_local_manual_edit(snap) is None
        assert not store.list_revision_deltas()
        assert store.get_artifact_snapshot(artifact.artifact_id).content_hash == artifact.content_hash

    goal = "请只生成一份 CSV 文件“草稿.csv”，汇总甲店和乙店数据。"
    calls = _writes(["草稿.csv", "草稿-工作稿.csv", "原始清单.md"])
    asyncio.run(_deliver(tmp_path, calls, memory=True, goal=goal, after_delivery=verify))


@pytest.mark.parametrize("issue", ["unavailable", "error"])
def test_identity_failure_keeps_delivery_without_reading_source(tmp_path, monkeypatch, issue):
    from freefall.stardive.engines.native import delivery

    def unavailable(path):
        if issue == "error":
            raise OSError("identity query failed")
        return ""

    monkeypatch.setattr(delivery, "delivery_identity", unavailable)
    monkeypatch.setattr(
        RevisionDeltaEngine, "on_artifact_registered", lambda *a, **kw: pytest.fail("ambiguous identity")
    )
    status, _, task, run, artifacts, copies = asyncio.run(_deliver(tmp_path, _writes(_BOTH), memory=True))
    assert status == "done" and task.status == run.status == "completed"
    assert len(artifacts) == len(copies) == 2


@pytest.mark.usefixtures("identifiable_files")
@pytest.mark.parametrize("when", ["off", "before_read", "after_read", "before_write", "between_files"])
def test_memory_checks_each_revision_read_and_write(tmp_path, monkeypatch, when):
    from freefall.stardive.agent_os import revision_delta

    async def verify(session, artifacts):
        store = session.agent_os_store
        snaps = store.list_recent_artifact_snapshots()
        assert len(snaps) == 2
        for snap in snaps:
            Path(snap.location).write_bytes(b"added,3\nnew,1\nthird,4\n")
        opened = []

        def disable():
            session.set_memory("", enabled=False)

        original_open = os.open
        original_read = revision_delta.read_delivery
        original_write = store.record_revision_delta

        def observe_open(*args, **kwargs):
            opened.append(args[0])
            return original_open(*args, **kwargs)

        def intercept_read(*args, **kwargs):
            if when == "before_read":
                disable()
            result = original_read(*args, **kwargs)
            if when == "after_read":
                disable()
            return result

        def intercept_write(*args, **kwargs):
            if when == "before_write":
                disable()
            result = original_write(*args, **kwargs)
            if when == "between_files":
                disable()
            return result

        with monkeypatch.context() as mp:
            mp.setattr(os, "open", observe_open)
            mp.setattr(revision_delta, "read_delivery", intercept_read)
            mp.setattr(store, "record_revision_delta", intercept_write)
            if when == "off":
                disable()
            expected = int(when == "between_files")
            assert await session.consolidator_scheduler.run_once(force=True) == expected
            assert len(store.list_revision_deltas()) == expected
            assert len(opened) == int(when not in ("off", "before_read"))
            assert not session.memory_on
            assert not RevisionDeltaEngine(store).scan_recent_manual_edits()
            assert RevisionDeltaEngine(store).scan_manual_edit_for_artifact(artifacts[0]) is None
            assert len(opened) == int(when not in ("off", "before_read"))
        assert store.list_recent_artifact_snapshots() == snaps
        session.set_memory("测试", enabled=True)
        assert await session.consolidator_scheduler.run_once() == 2 - expected
        assert len(store.list_revision_deltas()) == 2

    asyncio.run(_deliver(tmp_path, _writes(_BOTH), memory=True, after_delivery=verify))


@pytest.mark.usefixtures("identifiable_files")
@pytest.mark.parametrize("change", ["stop", "successor", "disabled", "replacement"])
def test_recheck_after_batch_commit_before_learning(tmp_path, monkeypatch, change):
    started = []

    def inject(engine, session):
        def change_owner(store, task, items):
            started.append(task.run_id)
            if change == "stop":
                session.stopping = True
            elif change == "successor":
                store.upsert_task(replace(task, run_id="new", status="queued"))
            elif change == "disabled":
                session.set_memory("", enabled=False)
            else:
                for item in items:
                    path = tmp_path / "visible" / Path(item.location).name
                    other = tmp_path / "other"
                    other.write_bytes(path.read_bytes())
                    other.replace(path)

        _after_commit(monkeypatch, change_owner)

    async def verify(session, artifacts):
        assert len(started) == 1
        assert not session.agent_os_store.list_recent_artifact_snapshots()
        assert not session.agent_os_store.list_revision_deltas()

    result = asyncio.run(_deliver(tmp_path, _writes(_BOTH), before_stop=inject, memory=True, after_delivery=verify))
    assert len(result[-1]) == len(result[-2]) == 2


@pytest.mark.usefixtures("identifiable_files")
@pytest.mark.parametrize("valid", [False, True])
def test_pdf_revision_uses_the_existing_structural_check(tmp_path, valid):
    from test_document_evidence import _make_minimal_pdf

    def place_pdf(engine, session):
        (handle,) = engine._active_runs.values()
        _make_minimal_pdf(handle.tool_ctx.workdir / "正式版.pdf", include_eof=valid)

    async def verify(session, artifacts):
        store = session.agent_os_store
        assert len(store.list_recent_artifact_snapshots()) == len(artifacts) == int(valid)
        if valid:
            (snap,) = store.list_recent_artifact_snapshots()
            assert snap.artifact_type == "pdf" and snap.location == str(tmp_path / "visible" / "正式版.pdf")
            Path(snap.location).write_bytes(b"%PDF-1.7" + b"x" * 4096)
            assert await session.consolidator_scheduler.run_once() == 0

    query = "请生成一份季度总结 PDF 文件。"
    result = asyncio.run(
        _deliver(
            tmp_path,
            [_tc("list", "workspace_list", {"path": "."})],
            goal=query,
            memory=True,
            before_stop=place_pdf,
            after_delivery=verify,
        )
    )
    assert result[0] == ("done" if valid else "incomplete")


@pytest.mark.usefixtures("identifiable_files")
def test_real_steer_survives_batch_and_identity_stays_local(tmp_path):
    def steer(engine, session):
        (handle,) = engine._active_runs.values()
        handle.tool_ctx.steer_notes.append("改成分点，精简一点")

    async def verify(session, artifacts):
        store = session.agent_os_store
        (snap,) = store.list_recent_artifact_snapshots()
        (card,) = store.list_revision_deltas()
        assert card.source_kind == "dialogue_revision" and "改成分点" in card.user_critiques
        assert card.artifact_id == snap.artifact_id == artifacts[0].artifact_id
        (task,) = store.list_tasks()
        view = session.context_views.build_slow_brain_view(
            task=task, raw_utterance="继续", intent_hint="继续", target_artifact_ref=snap.ref
        )
        assert "delivery_identity" in snap.metrics and snap.metrics["native_delivery"]
        assert snap.metrics["delivery_identity"] not in str((store.list_skill_playbooks(), card, view.brief_text))
        assert str(tmp_path / "visible") not in view.brief_text
        assert artifacts[0].location in view.brief_text

    asyncio.run(
        _deliver(
            tmp_path,
            _writes(["汇总.csv", "汇总.csv"]),
            goal="请生成一份季度汇总 CSV 文件。",
            before_stop=steer,
            memory=True,
            after_delivery=verify,
        )
    )


@pytest.mark.usefixtures("identifiable_files")
def test_descriptor_replacement_is_rejected_before_read(tmp_path, monkeypatch):
    path = tmp_path / "delivered.csv"
    path.write_bytes(b"original")
    identity = delivery_identity.delivery_identity(path)
    assert identity
    other = tmp_path / "other.csv"
    other.write_bytes(b"unexpected")
    real_open = os.open
    real_fdopen = os.fdopen
    opened = []

    def replace_at_open(target, flags):
        opened.append(target)
        other.replace(target)
        return real_open(target, flags)

    def watch_bytes(*args, **kwargs):
        stream = real_fdopen(*args, **kwargs)
        stream.read = lambda *_: pytest.fail("replacement bytes must not be read")
        return stream

    with monkeypatch.context() as mp:
        mp.setattr(os, "open", replace_at_open)
        mp.setattr(os, "fdopen", watch_bytes)
        assert delivery_identity.read_delivery(path, identity, max_bytes=1024, enabled=lambda: True) is None
    assert opened == [path] and path.read_bytes() == b"unexpected"


@pytest.mark.usefixtures("identifiable_files")
@pytest.mark.parametrize("second", [{"artifact_id": "A-1"}, {"derived_from": "A-1@1"}, {"derived_from": "A-1"}])
def test_siblings_do_not_become_dialogue_revisions(tmp_path, second):
    calls = _writes(_BOTH, register=False) + [
        _tc("r1", "artifact_register", {"path": _BOTH[0], "artifact_id": "A-1"}),
        _tc("r2", "artifact_register", {"path": _BOTH[1], **second}),
    ]

    async def verify(session, artifacts):
        store = session.agent_os_store
        assert len({a.artifact_id for a in artifacts}) == len(store.list_recent_artifact_snapshots()) == 2
        assert not store.list_revision_deltas()
        assert all(a.version == 1 for a in artifacts)

    status, _, _, _, artifacts, copies = asyncio.run(_deliver(tmp_path, calls, memory=True, after_delivery=verify))
    assert status == "done" and len(artifacts) == len(copies) == 2


@pytest.mark.usefixtures("identifiable_files")
def test_reenabling_during_scan_does_not_continue_prior_authority(tmp_path, monkeypatch):
    from freefall.stardive.agent_os import revision_delta

    async def verify(session, artifacts):
        store = session.agent_os_store
        snaps = store.list_recent_artifact_snapshots()
        assert len(snaps) == 2
        for snap in snaps:
            Path(snap.location).write_bytes(b"late,1\nadded,2\n")
        touched = []
        original = revision_delta.read_delivery

        def rotate(*args, **kwargs):
            data = original(*args, **kwargs)
            touched.append(True)
            session.set_memory("", enabled=False)
            session.set_memory("new", enabled=True)
            return data

        with monkeypatch.context() as mp:
            mp.setattr(revision_delta, "read_delivery", rotate)
            assert not RevisionDeltaEngine(store).scan_recent_manual_edits()
        assert len(touched) == 1 and not store.list_revision_deltas()
        assert len(RevisionDeltaEngine(store).scan_recent_manual_edits()) == 2

    asyncio.run(_deliver(tmp_path, _writes(_BOTH), memory=True, after_delivery=verify))
