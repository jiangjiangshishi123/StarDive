"""Offline Live file requests when the deliverable engine is unavailable."""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import brain_host
import pytest
from test_qwen_live_text_input import _StubAdapter, _make_session, _send
from test_self_quit import _make_native_turn

from freefall.live.qwen_direct import QwenDirectLiveAgent
from freefall.stardive.engines.base import EngineProbeResult
from freefall.stardive.engines.codex import CodexSlowBrainEngine

_CASE = json.loads(
    (Path(__file__).resolve().parents[1] / "protocol/client-contract/file_fallback_cases.json").read_text("utf-8")
)


def _session(monkeypatch, replies, budget, *, platform="macos", mode="drive"):
    brain_host.as_brain_host(monkeypatch, platform)
    session, client = _make_session(monkeypatch, mode=mode)
    session.platform = platform
    adapter = _StubAdapter(replies)
    agent = session._qwen_text_agent = QwenDirectLiveAgent(
        session, adapter=adapter, db_path=":memory:", max_steps=budget
    )
    agent._sync_agent_os_store()
    engine = session.slow_brain_engine = CodexSlowBrainEngine(session.coordinator, client_factory=lambda _: None)
    engine.probe = AsyncMock(return_value=EngineProbeResult("codex", installed=False, callable=False))
    engine.start_task = AsyncMock(side_effect=AssertionError("unavailable engine"))
    session._codex_probe_result = None
    monkeypatch.setattr(agent, "_resolve_slow_brain", lambda: None)
    monkeypatch.setattr(agent, "_trace", Mock(wraps=agent._trace))
    monkeypatch.setattr(session, "record_fastbrain_task", AsyncMock())
    return agent, client, adapter, engine


def _replies(client):
    return [
        {"type": m["type"], "data": m["data"]}
        for m in client.messages
        if m["type"] in ("say", "error") or (m["type"] == "live.transcript" and m["data"].get("role") == "agent")
    ]


def _assert_no_success(agent, client):
    assert [c.kwargs["status"] for c in agent._trace.call_args_list if c.args == ("turn_end",)] == [_CASE["turn_end"]]
    assert agent.stats["commands_dispatched"] == 0
    if agent.context.primary_goal is not None:
        assert agent.context.primary_goal.status == _CASE["goal"]
    assert not [m for m in client.messages if m["type"] == "computer.commands"]
    assert not [m for m in client.messages if m["type"] == "task.updated" and m["data"].get("state") == "done"]
    assert not agent.context.dialogue_history
    agent.s.record_fastbrain_task.assert_not_awaited()
    assert not agent.s.coordinator.store.list_artifacts()


@pytest.mark.parametrize("platform,mode", [("macos", "drive"), ("windows", "background")])
@pytest.mark.parametrize("budget", [1, 3])
@pytest.mark.parametrize("prefix", ["done ", "answer ", ""])
def test_unverified_file_claim_stops_after_at_most_one_correction(monkeypatch, platform, mode, budget, prefix):
    async def run():
        claims = [prefix + claim + "\n" for claim in _CASE["claims"]]
        agent, client, adapter, engine = _session(monkeypatch, claims, budget, platform=platform, mode=mode)
        try:
            await agent.run_text_once(_CASE["request"])
            engine.probe.assert_awaited_once()
            engine.start_task.assert_not_awaited()
            assert len(adapter.turn_texts) == min(budget, 2)
            assert not adapter.is_open and not agent._busy and agent._active_turn is None
            assert _replies(client) == [_CASE["text"]]
            assert agent.context.primary_goal is not None
            _assert_no_success(agent, client)
        finally:
            await agent.s.close()

    asyncio.run(run())


@pytest.mark.parametrize("prefix", ["done ", "answer ", ""])
@pytest.mark.parametrize("budget", [1, 3])
def test_file_request_transcribed_during_native_reply(monkeypatch, prefix, budget):
    async def run():
        agent, client, adapter, engine = _session(monkeypatch, [prefix + _CASE["claims"][1] + "\n"], budget)
        try:
            turn = _make_native_turn(
                agent,
                deltas=(prefix + _CASE["claims"][0] + "\n",),
                on_before_deltas=lambda current: setattr(current, "transcript", _CASE["request"]),
            )
            turn.raw_frame = agent.s.ring.newest()
            await agent._run_utterance(bytes(3200), prestreamed_audio=True, native_vad_turn=turn)
            engine.start_task.assert_not_awaited()
            assert len(adapter.turn_texts) == (0 if budget == 1 else 1)
            assert _replies(client) == [_CASE["live"]]
            assert turn.reply_emitted
            _assert_no_success(agent, client)
        finally:
            await agent.s.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "request_text,replies",
    [
        ("帮我写一句春天的短文", ["已为您起草：春风吹开了桃花。"]),
        ("请用 Codex 帮我想一个标题", ["已为您起草：从春天出发。"]),
        ("编写代码示例，直接贴在这里", ["已为您编写示例：print(1)"]),
        ("请帮我整理表格，贴在聊天里", ["已为您整理：项目 | 进度\n设计 | 完成"]),
        ("生成 markdown 文本，不要写文件", ["已为您生成以下内容：\n# 季度回顾"]),
        ("帮我做一份 PPT 大纲", ["已整理好提纲：背景、进度、预算。"]),
        ("帮我做一份 PPT 讲稿", ["已为您起草：大家好，今天介绍季度预算。"]),
        ("请用 Codex 帮我想一个标题", ["无法直接生成，但可以提供标题建议。"]),
        ("我只想知道如何生成 PPT", ["已整理好步骤：新建演示文稿，填入标题。"]),
        ("请用 Codex 介绍 Excel", ["已整理好简介：Excel 是电子表格软件。"]),
        ("帮我写个标题用在PPT", ["已为您起草：从春天出发。"]),
        ("做一份 PPT，直接贴在聊天里，不要生成文件", ["已为您生成提纲：起因、经过、结果。"]),
        ("只读，解释如何做一份PPT", ["已整理好步骤：先列提纲，再制作幻灯片。"]),
        (_CASE["request"], ["无法生成，请先登录。"]),
        (_CASE["request"], ["只有以下提纲，尚未生成文件。第一部分介绍现状，第二部分列出预算。"]),
        (_CASE["request"], [_CASE["claims"][0], "目前没有文件，无法交付。"]),
    ],
)
def test_only_unverified_file_claims_are_replaced(monkeypatch, request_text, replies):
    async def run():
        agent, client, adapter, engine = _session(monkeypatch, ["done " + r + "\n" for r in replies], len(replies))
        try:
            await agent.run_text_once(request_text)
            assert [m["data"]["text"] for m in _replies(client)] == [replies[-1]]
            assert len(adapter.turn_texts) == len(replies)
            assert agent.stats["commands_dispatched"] == 0
            engine.start_task.assert_not_awaited()
        finally:
            await agent.s.close()

    asyncio.run(run())


def test_file_fallback_does_not_reclassify_turns_with_input(monkeypatch):
    async def run():
        claim = _CASE["claims"][0]
        agent, client, adapter, _ = _session(monkeypatch, ["click 500 500\n", f"done {claim}\n"], 3)
        try:
            await agent.run_text_once(_CASE["request"])
            assert agent.stats["commands_dispatched"] == 1
            assert len(adapter.turn_texts) == 2
            assert [m["data"]["text"] for m in _replies(client)] == [claim]
            assert not agent.s.coordinator.store.list_artifacts()
        finally:
            await agent.s.close()

    asyncio.run(run())


@pytest.mark.parametrize("takeover", [False, True])
def test_interruption_during_file_correction_releases_turn_without_late_reply(monkeypatch, takeover):
    async def run():
        agent, client, adapter, _ = _session(monkeypatch, ["done " + _CASE["claims"][0] + "\n"], 3)
        correcting = asyncio.Event()
        original = adapter.stream_turn

        async def stream(**kwargs):
            if adapter.turn_texts:
                correcting.set()
                await asyncio.Event().wait()
            async for chunk in original(**kwargs):
                yield chunk

        monkeypatch.setattr(adapter, "stream_turn", stream)
        task = asyncio.create_task(agent.run_text_once(_CASE["request"]))
        try:
            await asyncio.wait_for(correcting.wait(), timeout=3)
            if takeover:
                agent._last_takeover_scope = "input"
                agent.cancel_tools()
            else:
                agent._interrupt_for_voice(stop=True)
            with suppress(asyncio.CancelledError):
                await task
            assert not _replies(client)
            assert not agent.context.dialogue_history
            assert not agent._busy and agent._active_turn is None and not adapter.is_open
            assert agent.context.primary_goal.status == ("paused" if takeover else "cancelled")
            assert agent.stats["commands_dispatched"] == 0
            agent.s.record_fastbrain_task.assert_not_awaited()
        finally:
            await agent.s.close()

    asyncio.run(run())


def test_verified_temporary_csv_bypasses_plain_reply_guard(monkeypatch):
    async def run():
        agent, client, adapter, _ = _session(monkeypatch, [], 1)

        def factory(workdir):
            updates = asyncio.Queue()

            async def request(method, params, **_):
                if method == "thread/start":
                    return {"thread": {"id": "thread-one"}}
                assert method == "turn/start"
                (workdir / "report.csv").write_text("quarter,units\nQ1,12\n", encoding="utf-8")
                task = agent.s._active_slow_brain_task
                owner = {"threadId": params["threadId"], "turnId": "turn-one"}
                delivery = {
                    "type": "artifactDelivered",
                    "artifact_type": "csv",
                    "path": "report.csv",
                    "task_id": task.task_id,
                    "run_id": task.run_id,
                    "matter_id": task.matter_id,
                }
                updates.put_nowait({"method": "item/completed", "params": {**owner, "item": delivery}})
                updates.put_nowait(
                    {"method": "turn/completed", "params": {**owner, "turn": {"id": "turn-one", "status": "completed"}}}
                )
                return {"turn": {"id": "turn-one"}}

            return Mock(start=AsyncMock(), subscribe=lambda _: updates, request=request, close=AsyncMock())

        agent.s.slow_brain_engine = CodexSlowBrainEngine(agent.s.coordinator, client_factory=factory)
        try:
            await agent.run_text_once("生成一份季度汇报 CSV")
            assert not adapter.turn_texts
            (artifact,) = agent.s.coordinator.store.list_artifacts()
            assert artifact.verification_status == "verified"
            assert Path(artifact.location).read_text(encoding="utf-8") == "quarter,units\nQ1,12\n"
            # Progress may repeat. Only the last, completed answer can announce the file.
            *progress, delivery = _replies(client)
            assert progress
            for update in progress:
                assert update["type"] == "live.transcript"
                assert update["data"]["final"] is False
                assert "report.csv" not in update["data"]["text"]
            assert delivery["type"] == "say" and delivery["data"].get("kind") != "question"
            assert "report.csv" in delivery["data"]["text"]
            assert agent.context.primary_goal.status == "done"
        finally:
            await agent.s.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "request_text",
    [
        "生成 Markdown 文件",
        "做一份预算 Excel 表格",
        "生成一份 PDF",
        "帮我生成一份季度汇报PPT吧",
        "请生成一份PPT文件给我",
        "把这张表整理成 Excel 文件，谢谢",
        "请做一份 PPT 报告",
        "生成一份 PPT 文稿",
        "帮我写季度汇报PPT",
        "生成一份季度汇报PPT并保存到桌面",
    ],
)
def test_explicit_file_targets_keep_the_same_correction_budget(monkeypatch, request_text):
    async def run():
        first, second = _CASE["claims"]
        agent, client, adapter, _ = _session(monkeypatch, ["done " + first + "\n", second + "\n"], 3)
        try:
            await agent.run_text_once(request_text)
            assert _replies(client) == [_CASE["text"]]
            assert len(adapter.turn_texts) == 2
            _assert_no_success(agent, client)
        finally:
            await agent.s.close()

    asyncio.run(run())


@pytest.mark.parametrize("final", ["", "请帮我想一个标题"])
def test_partial_file_request_is_not_a_final_file_instruction(monkeypatch, final):
    async def run():
        agent, client, _, _ = _session(monkeypatch, [], 1)
        reply = "已为您起草：从春天出发。"
        try:
            turn = _make_native_turn(
                agent,
                transcript_partial=_CASE["request"],
                deltas=(f"done {reply}\n",),
                on_before_deltas=lambda current: setattr(current, "transcript", final),
            )
            turn.raw_frame = agent.s.ring.newest()
            await agent._run_utterance(bytes(3200), prestreamed_audio=True, native_vad_turn=turn)
            assert [m["data"]["text"] for m in _replies(client)] == [reply]
        finally:
            await agent.s.close()

    asyncio.run(run())


@pytest.mark.parametrize("platform", ["macos", "windows"])
def test_live_typed_file_failure_leaves_the_next_request_available(monkeypatch, platform):
    async def run():
        answer = _CASE["next_answer"]["text"]
        agent, client, adapter, _ = _session(
            monkeypatch, ["done " + _CASE["claims"][0] + "\n", f"done {answer}\n"], 1, platform=platform
        )
        session = agent.s
        session._qwen_text_agent = None
        session.live = agent
        ended = asyncio.Event()
        trace = agent._trace

        def track(event, **fields):
            trace(event, **fields)
            if event == "turn_end":
                ended.set()

        monkeypatch.setattr(agent, "_trace", Mock(side_effect=track))
        await agent.start()
        try:
            await _send(session, "input.text.append", text=_CASE["request"])
            await asyncio.wait_for(ended.wait(), timeout=3)
            assert _replies(client) == [_CASE["live"]]
            _assert_no_success(agent, client)
            ended.clear()
            await _send(session, "input.text.append", text="第四季度从几月开始？")
            await asyncio.wait_for(ended.wait(), timeout=3)
            assert _replies(client) == [_CASE["live"], {"type": "say", "data": {"text": answer}}]
            assert len(adapter.turn_texts) == 2
            assert [r.assistant_text for r in agent.context.dialogue_history] == [answer]
            assert agent.context.primary_goal.status == "done"
            session.record_fastbrain_task.assert_awaited_once()
        finally:
            await session.close()

    asyncio.run(run())
