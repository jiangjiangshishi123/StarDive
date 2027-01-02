"""Offline checks for memory-off native tasks at the Live and background entry points."""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from pathlib import Path

import brain_host
import pytest
from test_native_slow_brain import _ScriptedToolModelClient, _tc
from test_qwen_live_text_input import _make_session, _send, _StubAdapter

from freefall.live.qwen_direct import QwenDirectLiveAgent
from freefall.providers import chatgpt
from freefall.providers.tool_stream import TextDelta, TurnDone
from freefall.stardive.agent_os.models import RuleScope, SkillPlaybookRecord, TaskRecord
from freefall.stardive.agent_os.revision_delta import RevisionDeltaEngine
from freefall.stardive.agent_os.store import AgentOSStore
from freefall.stardive.engines.base import EngineApprovalDecision

_CASES = json.loads(
    (Path(__file__).parents[1] / "protocol/client-contract/native_private_task_cases.json").read_text(encoding="utf-8")
)


def _seed(coord, root):
    store = coord.store
    store.update_user_profile(role_summary="旧画像甲")
    store.upsert_rule(scope_kind=RuleScope.GLOBAL, scope_id="global", rule_key="style", value="旧规则乙")
    store.upsert_matter(matter_id="M", title="旧事项丙")
    coord.set_current_matter("M")
    coord.register_artifact(artifact_type="markdown", title="旧文档丁", location="旧文档丁.md", summary="旧摘要戊")
    coord.ingest_user_input("预算改成旧数据己")
    ws = root / "workspaces" / "default"
    ws.mkdir(parents=True)
    (ws / "旧文档丁.md").write_text("旧文档内容", encoding="utf-8")


def _snapshot(store):
    return (
        store.list_tasks(),
        store.list_authorized_engine_runs(engine_kind="stardive_native"),
        store.list_events(),
        store.list_artifacts(),
        store.list_rules(),
        store.list_matters(),
        store.get_user_profile(import_markdown=False).format_brief(),
    )


@contextmanager
def _watch_history(store):
    """Record table access without saving SQL, prompt text or any encrypted content."""
    accesses = set()

    def inspect_sql(statement):
        for table in (
            "os_events",
            "os_engine_runs",
            "os_matters",
            "os_tasks",
            "os_artifacts",
            "os_artifact_snapshots",
            "os_revision_deltas",
            "os_skill_playbooks",
            "os_memory_rules",
            "user_profile_enc",
        ):
            if table in statement:
                accesses.add(table)

    store.db.set_trace_callback(inspect_sql)
    try:
        yield accesses
    finally:
        store.db.set_trace_callback(None)


def _setup(monkeypatch, tmp_path):
    monkeypatch.setattr(chatgpt, "find_codex", lambda: None)
    monkeypatch.delenv("STARDIVE_SLOW_BRAIN_ENGINE", raising=False)
    s, ws = _make_session(monkeypatch, mode="background")
    s.cfg.data_dir = str(tmp_path)
    s.set_memory("练习偏好", enabled=True)
    return s, ws


def _ask():
    return [_tc("q", "ask_user", {"question": _CASES["question"]}), TurnDone("tool_calls")]


def _finish():
    return [TextDelta(_CASES["result"]), TurnDone("stop")]


@pytest.mark.parametrize("platform", _CASES["platforms"])
@pytest.mark.parametrize("case", _CASES["cases"], ids=lambda case: case["id"])
def test_live_native_private_task(monkeypatch, tmp_path, case, platform):
    async def run():
        brain_host.as_brain_host(monkeypatch, platform)
        s, ws = _setup(monkeypatch, tmp_path)
        s.platform = platform
        managed = case["managed"]
        adapter = _StubAdapter([])
        agent = QwenDirectLiveAgent(s, adapter=adapter, db_path=None if managed else ":memory:", max_steps=1)
        s.live = agent
        agent._codex_visible_output_dir = tmp_path / "visible"
        store = s.agent_os_store
        assert agent._managed_disk_db is managed
        db_path = Path(store.cold_store.path)
        if managed:
            assert db_path.resolve().is_relative_to(tmp_path.resolve())
        _seed(s.coordinator, tmp_path)
        client = _ScriptedToolModelClient([_ask(), _finish(), _finish()])
        s.slow_brain_engine._explicit_model_client = client
        wire = case["entry"] == "input.text.append"
        finished = asyncio.Event()
        original = agent._run_utterance

        async def observed(*args, **kwargs):
            try:
                await original(*args, **kwargs)
            finally:
                finished.set()

        async def submit(text):
            if wire:
                finished.clear()
                await _send(s, "input.text.append", text=text)
                await asyncio.wait_for(finished.wait(), timeout=5)
            else:
                await agent.run_text_once(text)

        try:
            if wire:
                monkeypatch.setattr(agent, "_run_utterance", observed)
                await agent.start()
            s.set_memory("", enabled=False)
            if wire:
                await agent.context.writes.join()
            before = _snapshot(store)
            epoch = store.privacy_epoch()
            with _watch_history(store) as reads:
                await submit(_CASES["request"])
                await submit(_CASES["answer"])
                await submit(_CASES["next_request"])
            assert not adapter.turn_texts
            assert len(client.calls) == 3
            first, answer, following = [str(c["messages"]) for c in client.calls]
            assert _CASES["request"] in first and _CASES["request"] in answer
            assert _CASES["answer"] in answer and _CASES["question"] in answer
            assert _CASES["next_request"] in following and _CASES["answer"] not in following
            assert _CASES["result"] in str(ws.messages)
            assert "旧" not in first + answer + following
            assert not reads
            assert _snapshot(store) == before
            assert all(set(_CASES["available_tools"]).issubset(c["tool_names"]) for c in client.calls)
            s.set_memory("练习偏好", enabled=True)
            assert _snapshot(store) == before
            # Re-enabling resets the transient Live store, never the preserved SQLite file.
            if managed:
                assert store.privacy_epoch() == epoch
            else:
                assert store.privacy_epoch() > epoch
        finally:
            s.live = None
            await agent.close()
        if managed:
            reopened = AgentOSStore(db_path=db_path, encrypt=True)
            try:
                assert _snapshot(reopened) == before
                assert reopened.get_user_profile().role_summary == "旧画像甲"
            finally:
                reopened.close()

    asyncio.run(run())


@pytest.mark.parametrize("allow_tools", [False, True])
@pytest.mark.parametrize("background", [False, True])
def test_host_private_tasks_leave_old_threads_alone(monkeypatch, tmp_path, allow_tools, background):
    async def run():
        s, _ = _setup(monkeypatch, tmp_path)
        coord = s.ensure_agent_os(db_path=str(tmp_path / "practice.sqlite"), start_scheduler=False)
        host = s.slow_brain_host
        _seed(coord, tmp_path)
        client = _ScriptedToolModelClient([_ask(), _finish(), _finish()])
        host.engine._explicit_model_client = client
        try:
            old = await host.submit("旧任务庚", background=False, skip_preflight=True)
            assert old.status == "awaiting_input"
            s.set_memory("", enabled=False)
            before = _snapshot(coord.store)
            with _watch_history(coord.store) as reads:
                result = await host.submit(
                    _CASES["request"],
                    background=background,
                    allow_tools=allow_tools,
                    matter_id_override="M",
                    target_artifact_ref=coord.focus_artifact_ref,
                )
                if background:
                    await result.run.asyncio_task
                assert result.run.status == "completed"
                assert result.run.task.matter_id is None
                assert result.run.task.engine_thread_id != old.run.task.engine_thread_id
            assert not reads
            assert "旧" not in str(client.calls[1]["messages"])
            assert _CASES["request"] in str(client.calls[1]["messages"])
            assert _snapshot(coord.store) == before
            s.set_memory("练习偏好", enabled=True)
            again = await host.submit("重新开启后的请求", background=False, skip_preflight=True)
            assert again.status == "completed"
            assert "旧画像甲" in str(client.calls[-1]["messages"])
            assert _CASES["request"] not in str(client.calls[-1]["messages"])
        finally:
            coord.store.close()

    asyncio.run(run())


@pytest.mark.parametrize("restriction", _CASES["restrictions"], ids=lambda case: case["id"])
def test_private_tools_and_same_task_followup(monkeypatch, tmp_path, restriction):
    async def run():
        s, _ = _setup(monkeypatch, tmp_path)
        coord = s.ensure_agent_os(db_path=":memory:", start_scheduler=False)
        host = s.slow_brain_host
        _seed(coord, tmp_path)
        user_dir = tmp_path / "user-skills"
        skill = user_dir / "persona" / "SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text("---\nid: persona\ndescription: 旧习惯\n---\n旧技能正文", encoding="utf-8")
        host.engine.skill_manager.user_dir = user_dir
        deck = "<!doctype html><html><body><section>本次用户提供的表格</section></body></html>"
        client = _ScriptedToolModelClient(
            [
                [
                    _tc("m", "matter_memory_read", {}),
                    _tc("s", "skill_load", {"skill_id": "persona"}),
                    _tc("l", "workspace_list", {}),
                    TurnDone("tool_calls"),
                ],
                _ask(),
                [
                    _tc("w", "workspace_write", {"path": "新表.html", "content": deck}),
                    TurnDone("tool_calls"),
                ],
                _finish(),
                [_tc("list", "workspace_list", {}), TurnDone("tool_calls")],
                _finish(),
            ]
        )
        host.engine._explicit_model_client = client
        try:
            if not restriction["session_enabled"]:
                s.set_memory("", enabled=False)
            before = _snapshot(coord.store)
            decision = await host.submit(
                "做个PPT", background=False, allow_history=restriction["allow_history"], workdir=tmp_path
            )
            assert decision.status == "awaiting_preflight" and "旧" not in decision.reply_text
            asking = await host.handle_concurrent_input("仅围绕当次资料，网页演示也可以", background=False)
            assert asking.submit_outcome.status == "awaiting_input"
            assert asking.submit_outcome.run.private_task is decision.run.private_task
            assert asking.submit_outcome.run.workdir == decision.run.workdir
            answered = await host.handle_concurrent_input(_CASES["answer"], background=False)
            assert answered.submit_outcome.status == "completed"
            messages = str(client.calls[-1]["messages"])
            assert "旧" not in messages
            assert "已隔离历史事项与个人偏好" in messages
            assert "仅围绕当次资料" in messages and _CASES["answer"] in messages
            assert answered.submit_outcome.result.artifacts[0].title == "新表"
            saved = Path(answered.submit_outcome.result.artifacts[0].location)
            assert saved.parent == decision.run.workdir
            assert not saved.is_relative_to(tmp_path)
            assert not saved.is_relative_to(tmp_path / "workspaces")
            fresh = await host.submit(
                _CASES["next_request"], background=False, allow_history=restriction["allow_history"]
            )
            assert fresh.run.workdir != saved.parent
            assert "新表" not in str(client.calls[-1]["messages"])
            assert saved.read_text(encoding="utf-8") == deck
            assert _snapshot(coord.store) == before
            assert not list(tmp_path.rglob(".stardive_scratch"))
            if restriction["session_enabled"]:
                allowed = await host.submit("另一份已授权的练习", background=False, skip_preflight=True)
                assert allowed.status == "completed"
                assert "旧画像甲" in str(client.calls[-1]["messages"])
                assert "新表" not in str(client.calls[-1]["messages"])
        finally:
            coord.store.close()

    asyncio.run(run())


@pytest.mark.parametrize("pause", ["preflight", "ask"])
@pytest.mark.parametrize("action", ["stop", "replace", "toggle"])
def test_live_private_question_boundaries(monkeypatch, tmp_path, pause, action):
    async def run():
        s, _ = _setup(monkeypatch, tmp_path)
        agent = QwenDirectLiveAgent(s, adapter=_StubAdapter([]), max_steps=1)
        s.live = agent
        store = s.agent_os_store
        _seed(s.coordinator, tmp_path)
        client = _ScriptedToolModelClient([_ask(), _finish()] if pause == "ask" else [_finish()])
        s.slow_brain_engine._explicit_model_client = client
        try:
            s.set_memory("", enabled=False)
            before = _snapshot(store)
            await agent.run_text_once("做个PPT" if pause == "preflight" else _CASES["request"])
            assert agent._pending_awaiting_task_id or agent._pending_codex_ask_query
            n = len(client.calls)
            if action == "stop":
                await agent.run_text_once("停")
                assert len(client.calls) == n
            elif action == "toggle":
                s.set_memory("练习偏好", enabled=True)
                s.set_memory("", enabled=False)
            else:
                await agent.run_text_once(_CASES["next_request"])
                assert len(client.calls) == n + 1
                assert _CASES["question"] not in str(client.calls[-1]["messages"])
                assert _CASES["request"] not in str(client.calls[-1]["messages"])
            assert not agent._pending_awaiting_task_id and not agent._pending_codex_ask_query
            assert _snapshot(store) == before
        finally:
            s.live = None
            await agent.close()

    asyncio.run(run())


def test_private_approved_object_and_workspace_remain_scoped(monkeypatch, tmp_path):
    async def run():
        s, _ = _setup(monkeypatch, tmp_path)
        s.set_memory("", enabled=False)
        coord = s.ensure_agent_os(start_scheduler=False)
        host = s.slow_brain_host
        source = tmp_path / "source.txt"
        source.write_text("当次提供的对象" + "文" * 5200 + "末尾", encoding="utf-8")
        current_frame = s.ring.newest()
        requests = []

        async def approve(request):
            requests.append(request.raw_params)
            return EngineApprovalDecision(approved=not request.raw_params["write"])

        client = _ScriptedToolModelClient(
            [
                [_tc("r", "workspace_read", {"path": str(source)}), TurnDone("tool_calls")],
                [_tc("w", "workspace_write", {"path": str(source), "content": "改写"}), TurnDone("tool_calls")],
                _finish(),
            ]
        )
        host.engine._explicit_model_client = client
        try:
            before = _snapshot(coord.store)
            result = await host.submit(
                "只读本轮资料",
                workdir=tmp_path,
                background=False,
                approval_callback=approve,
                initial_frame=current_frame,
                allow_desktop=False,
            )
            assert [r["write"] for r in requests] == [False, True]
            assert all(r["path"] == str(source.resolve()) for r in requests)
            assert current_frame in client.calls[0]["messages"][1].images
            assert "screen_observe" not in client.calls[0]["tool_names"]
            content = str(client.calls[-1]["messages"])
            assert "当次提供的对象" in content and "末尾" in content and "outside_workspace_denied" in content
            assert result.result.evidence_state.value == "denied"
            assert not (result.run.workdir / ".stardive_scratch").exists()
            assert not list(tmp_path.rglob(".stardive_scratch"))
            assert source.read_text(encoding="utf-8").startswith("当次提供的对象")
            assert _snapshot(coord.store) == before
        finally:
            coord.store.close()

    asyncio.run(run())


def test_private_native_stop_and_observation_invalidation(monkeypatch, tmp_path):
    async def run():
        s, _ = _setup(monkeypatch, tmp_path)
        coord = s.ensure_agent_os(start_scheduler=False)
        host = s.slow_brain_host
        started = asyncio.Event()
        release = asyncio.Event()

        class Client(_ScriptedToolModelClient):
            async def stream_turn(self, messages, **kwargs):
                started.set()
                await release.wait()
                yield TurnDone("cancelled")

        host.engine._explicit_model_client = Client([])
        try:
            s.set_memory("", enabled=False)
            before = _snapshot(coord.store)
            outcome = await host.submit("单次练习", background=True)
            await asyncio.wait_for(started.wait(), timeout=5)
            task = outcome.run.task
            ctx = host.engine._active_runs[task.task_id].tool_ctx
            assert ctx.coordinator is not coord and ctx.coordinator.write_lease is coord.write_lease
            assert ctx.tool_gate.coord is ctx.coordinator
            tok = ctx.coordinator.issue_observation(task_id=task.task_id, run_id=task.run_id)
            coord.invalidate_observations("user_takeover")
            ok, _ = ctx.coordinator.validate_observation(tok.observation_id, task_id=task.task_id, run_id=task.run_id)
            assert not ok
            assert await s.slow_brain_engine.interrupt_task(task)
            assert ctx.cancel_event.is_set() and ctx.tool_gate.is_run_revoked(task.run_id)
            release.set()
            result = await asyncio.wait_for(outcome.run.asyncio_task, timeout=5)
            assert result.status == "interrupted"
            assert not host.engine._active_runs and host.active_run is None
            assert _snapshot(coord.store) == before
        finally:
            release.set()
            coord.store.close()

    asyncio.run(run())


def test_disabled_startup_skips_recovery_and_toggle_drops_question(monkeypatch, tmp_path):
    async def run():
        s, _ = _setup(monkeypatch, tmp_path)
        path = tmp_path / "saved.sqlite"
        store = AgentOSStore(db_path=path)
        try:
            store.upsert_task(TaskRecord(task_id="previous", matter_id=None, goal="旧任务", status="running"))
            before = _snapshot(store)
        finally:
            store.close()
        s.set_memory("", enabled=False)
        coord = s.ensure_agent_os(db_path=str(path), start_scheduler=False)
        host = s.slow_brain_host
        client = _ScriptedToolModelClient([_ask()])
        host.engine._explicit_model_client = client
        try:
            assert _snapshot(coord.store) == before
            assert not host.recover_interrupted_on_startup()
            asked = await host.submit(_CASES["request"], background=False)
            assert asked.status == "awaiting_input"
            s.set_memory("练习偏好", enabled=True)
            assert not (await host.handle_concurrent_input("确认")).handled
            assert len(client.calls) == 1
            assert _snapshot(coord.store) == before
        finally:
            coord.store.close()

    asyncio.run(run())


def test_private_live_missing_target_asks_without_listing_old_files(monkeypatch, tmp_path):
    async def run():
        s, ws = _setup(monkeypatch, tmp_path)
        agent = QwenDirectLiveAgent(s, adapter=_StubAdapter([]))
        s.live = agent
        _seed(s.coordinator, tmp_path)
        client = _ScriptedToolModelClient([_finish()])
        s.slow_brain_engine._explicit_model_client = client
        try:
            s.set_memory("", enabled=False)
            await agent.run_text_once("帮我修改上次那份PPT")
            assert not client.calls
            assert agent._pending_codex_ask_query
            assert "旧文档丁" not in str(ws.messages) and "旧事项丙" not in str(ws.messages)
        finally:
            s.live = None
            await agent.close()

    asyncio.run(run())


def test_private_context_does_not_consult_the_shared_store(monkeypatch, tmp_path):
    s, _ = _setup(monkeypatch, tmp_path)
    coord = s.ensure_agent_os(start_scheduler=False)
    try:
        _seed(coord, tmp_path)
        task = TaskRecord(task_id="private", matter_id="M", goal="本轮用户原文", status="running")
        with _watch_history(coord.store) as reads:
            view = s.context_views.build_slow_brain_view(
                task=task,
                raw_utterance=task.goal,
                intent_hint="禁止发送",
                target_artifact_ref=coord.focus_artifact_ref,
                allow_history=False,
            )
        assert not reads
        assert task.goal in view.brief_text and "禁止发送" in view.brief_text
        assert view.matter_id is None and not view.artifacts and not view.authorized_thread_ids
        assert not view.effective_rules and not view.summary_md and not view.immediate_facts
    finally:
        coord.store.close()


@pytest.mark.parametrize("restriction", _CASES["restrictions"], ids=lambda case: case["id"])
def test_private_host_never_learns_while_answering(monkeypatch, tmp_path, restriction):
    async def run():
        s, _ = _setup(monkeypatch, tmp_path)
        coord = s.ensure_agent_os(db_path=str(tmp_path / "history.sqlite"), start_scheduler=False)
        host = s.slow_brain_host
        _seed(coord, tmp_path)
        coord.store.upsert_skill_playbook(SkillPlaybookRecord(skill_id="ppt-deck", patterns=({"rule": "旧风格"},)))
        if not restriction["session_enabled"]:
            s.set_memory("", enabled=False)
        before = _snapshot(coord.store)
        captured = []
        original = RevisionDeltaEngine.on_artifact_registered
        get_profile = AgentOSStore.get_user_profile
        get_playbook = AgentOSStore.get_skill_playbook

        def profile(store, **kwargs):
            if kwargs.get("allow_history", True):
                captured.append("profile")
            return get_profile(store, **kwargs)

        def playbook(store, skill_id):
            captured.append("playbook")
            return get_playbook(store, skill_id)

        def registered(engine, **kwargs):
            captured.append(kwargs["artifact"].title)
            return original(engine, **kwargs)

        monkeypatch.setattr(RevisionDeltaEngine, "on_artifact_registered", registered)
        monkeypatch.setattr(AgentOSStore, "get_user_profile", profile)
        monkeypatch.setattr(AgentOSStore, "get_skill_playbook", playbook)
        client = _ScriptedToolModelClient(
            [
                [_tc("p", "matter_memory_read", {"section": "profile"}), TurnDone("tool_calls")],
                _ask(),
                [
                    _tc("s", "skill_load", {"skill_id": "ppt-deck"}),
                    _tc("m", "matter_memory_read", {"section": "revisions"}),
                    _tc("w", "workspace_write", {"path": "提纲.md", "content": "# 当次提纲"}),
                    _tc("a", "artifact_register", {"path": "提纲.md"}),
                    _tc("n", "workspace_write", {"path": "说明.md", "content": "# 当次说明"}),
                    TurnDone("tool_calls"),
                ],
                _finish(),
            ]
        )
        host.engine._explicit_model_client = client
        try:
            with _watch_history(coord.store) as reads:
                start = await host.submit(
                    "关于本次花展的练习，只用我刚提供的材料",
                    background=True,
                    allow_history=restriction["allow_history"],
                    matter_id_override="M",
                    target_artifact_ref=coord.focus_artifact_ref,
                )
                assert (await start.run.asyncio_task).status == "awaiting_input"
                answer = await host.handle_concurrent_input(_CASES["answer"], background=True)
                result = await answer.submit_outcome.run.asyncio_task
            assert result.status == "completed" and result.thread_id == start.run.task.engine_thread_id
            assert {a.title for a in result.artifacts} == {"提纲", "说明"}
            assert not reads and not captured
            assert _snapshot(coord.store) == before
            messages = str(client.calls[-1]["messages"])
            assert "旧画像甲" not in messages and "旧风格" not in messages
            assert "来源=builtin" in messages and _CASES["answer"] in messages
            assert messages.count("已隔离历史事项与个人偏好") == 2
        finally:
            coord.store.close()

    asyncio.run(run())


@pytest.mark.parametrize("restriction", _CASES["restrictions"], ids=lambda case: case["id"])
def test_private_host_requires_current_target(monkeypatch, tmp_path, restriction):
    async def run():
        s, _ = _setup(monkeypatch, tmp_path)
        coord = s.ensure_agent_os(start_scheduler=False)
        host = s.slow_brain_host
        client = _ScriptedToolModelClient([])
        host.engine._explicit_model_client = client
        try:
            _seed(coord, tmp_path)
            if not restriction["session_enabled"]:
                s.set_memory("", enabled=False)
            with _watch_history(coord.store) as reads:
                result = await host.submit(
                    "帮我修改上次那份PPT", background=False, allow_history=restriction["allow_history"]
                )
            assert result.status == "awaiting_preflight" and result.decision.reason == "current_target_missing"
            assert "旧文档丁" not in result.reply_text and not reads and not client.calls
            assert (await host.handle_concurrent_input("停")).handled and host.active_run is None
        finally:
            coord.store.close()

    asyncio.run(run())


@pytest.mark.parametrize("choice", [1, 2])
def test_authorized_host_keeps_style_choice_and_personal_skills(monkeypatch, tmp_path, choice):
    async def run():
        s, _ = _setup(monkeypatch, tmp_path)
        coord = s.ensure_agent_os(start_scheduler=False)
        host = s.slow_brain_host
        client = _ScriptedToolModelClient(
            [[_tc("s", "skill_load", {"skill_id": "ppt-deck"}), TurnDone("tool_calls")], _ask()]
        )
        host.engine._explicit_model_client = client
        try:
            _seed(coord, tmp_path)
            coord.store.upsert_skill_playbook(
                SkillPlaybookRecord(
                    skill_id="ppt-deck",
                    patterns=({"rule": "保留练习图例"},),
                    conflict={
                        "dim": "brevity",
                        "note": "风格不同",
                        "default_label": "精简版",
                        "recent_label": "详细版",
                    },
                )
            )
            first = await host.submit("帮我做一份新能源汽车2027趋势分析PPT", background=False)
            assert first.status == "awaiting_preflight" and first.decision.reason == "playbook_style_conflict"
            assert not client.calls
            answered = await host.handle_concurrent_input(f"选{choice}", background=False)
            assert answered.submit_outcome.status == "awaiting_input"
            messages = str(client.calls[-1]["messages"])
            assert first.decision.options[choice - 1].style_directive in messages
            assert "旧画像甲" in messages and "保留练习图例" in messages
            assert coord.store.get_skill_playbook("ppt-deck").conflict is None
            assert (await host.handle_concurrent_input("停")).handled
        finally:
            coord.store.close()

    asyncio.run(run())


@pytest.mark.parametrize("force", [True, False])
@pytest.mark.parametrize("toggle", ["before", "during", "off_on", "on"])
def test_memory_pause_fences_background_revision_scan(monkeypatch, tmp_path, force, toggle):
    async def run():
        s, _ = _setup(monkeypatch, tmp_path)
        coord = s.ensure_agent_os(start_scheduler=False)
        scheduler = s.consolidator_scheduler
        summaries, scans = [], []

        async def summarize(*_args):
            summaries.append(True)
            if len(summaries) == 1 and toggle in ("during", "off_on"):
                s.set_memory("", enabled=False)
                if toggle == "off_on":
                    s.set_memory("练习偏好", enabled=True)
            return "合成练习摘要"

        def scan(_engine):
            scans.append(True)
            return []

        monkeypatch.setattr(s.consolidator, "_summarize_fn", summarize)
        monkeypatch.setattr(RevisionDeltaEngine, "scan_recent_manual_edits", scan)
        try:
            for mid in ("M1", "M2"):
                coord.store.upsert_matter(matter_id=mid, title=mid)
                coord.store.append_event(
                    conversation_id="test", matter_id=mid, task_id=None, kind="fact_update", source="user", payload={}
                )
            if toggle == "before":
                s.set_memory("", enabled=False)
            before = _snapshot(coord.store)
            updated = await scheduler.run_once(force=force)
            if toggle == "on":
                assert len(summaries) == updated == 2 and len(scans) == 1
            else:
                assert len(summaries) == (0 if toggle == "before" else 1)
                assert updated == 0 and not scans
                assert _snapshot(coord.store) == before
                s.set_memory("练习偏好", enabled=True)
                assert await scheduler.run_once(force=force) == 2
                assert len(scans) == 1
        finally:
            coord.store.close()

    asyncio.run(run())
