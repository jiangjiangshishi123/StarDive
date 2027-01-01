"""Check actual outbound requests with synthetic in-memory clients and model peers."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import brain_host
from freefall.live.qwen_direct import QwenDirectLiveAgent, _READONLY_HINT
from freefall.stardive.adapters import qwen_realtime
from test_qwen_live_text_input import _make_session
from test_qwen_native_vad import VOICE, _NativeVadPeer, _native_live, _until
from test_smart_memory_and_slowbrain import _FakeSlowProvider

_CONTRACT = json.loads(
    (Path(__file__).parents[1] / "protocol/client-contract/readonly_completion_cases.json").read_text(encoding="utf-8")
)
_HINT = _CONTRACT["instruction"]
_QUERY = _CONTRACT["cases"][0]["query"]
_REPLY = "全部完成。"


def _setup(monkeypatch, platform, mode, *replies):
    brain_host.as_brain_host(monkeypatch, platform)
    session, client = _make_session(monkeypatch, mode=mode)
    session.platform = platform
    peer = _NativeVadPeer(manual_replies=list(replies) or [f"done {_REPLY}\n"])
    monkeypatch.setattr(qwen_realtime, "ws_connect", AsyncMock(return_value=peer))
    slow = _FakeSlowProvider(reply=_REPLY)
    agent = QwenDirectLiveAgent(
        session,
        adapter=qwen_realtime.QwenRealtimeAdapter("offline"),
        db_path=":memory:",
        slow_provider=slow,
        max_steps=2,
    )
    return agent, client, peer, slow


def _texts(peer):
    return [
        part["text"]
        for event in peer.sent
        if event["type"] == "conversation.item.create"
        for part in event["item"]["content"]
        if part["type"] == "input_text"
    ]


@pytest.mark.parametrize("platform,mode", [("macos", "drive"), ("windows", "background")])
@pytest.mark.parametrize("case", _CONTRACT["cases"], ids=lambda case: case["id"])
def test_readonly_completion_on_wire(monkeypatch, platform, mode, case):
    async def run():
        query = case["query"]
        reply = case.get("reply", _REPLY)
        agent, client, peer, slow = _setup(monkeypatch, platform, mode, f"done {reply}\n")
        recall = []
        original = agent.context.long_term_memory_block

        def capture(**kwargs):
            recall.append(kwargs["query"])
            return original(**kwargs)

        monkeypatch.setattr(agent.context, "long_term_memory_block", capture)
        try:
            await agent.run_text_once(query)
            kinds = [e["type"] for e in peer.sent]
            requests = 2 if case.get("hollow_retry") else 1
            assert kinds.count("response.create") == kinds.count("input_image_buffer.append") == requests
            assert kinds.count("session.update") == 1 and not slow.calls
            assert not [e for e in client.messages if e["type"] in ("computer.commands", "frame.request")]
            replies = [e["data"]["text"] for e in client.messages if e["type"] == "say"]
            assert _HINT not in agent.context.latest_turn_text() + agent.context.checkpoint_payload()
            assert _HINT not in str(recall) + str(client.messages)
            assert _HINT not in agent.context.system_prompt
            if case.get("hollow_retry"):
                # A bare completion claim for an unexecuted edit must still trigger
                # the existing action retry. Neither prediction is a read-only check.
                first, retry = _texts(peer)
                assert query in first and "cmds=0" in retry
                assert all(_HINT not in text and _READONLY_HINT not in text for text in (first, retry))
                assert replies == ["本轮未实际执行任何桌面操作，屏幕未发生变化。请确认当前页面或换种说法重试。"]
                assert not agent.context.dialogue_history
                assert agent.context.primary_goal.status == "incomplete"
                return
            assert replies == [reply]
            assert agent.context.dialogue_history[-1].user_text == query
            [prompt] = _texts(peer)
            assert query in prompt
            if case["include"]:
                assert _READONLY_HINT in prompt and prompt.count(query) == 1
                assert recall == [f"{_READONLY_HINT}\n{query}"]
            assert prompt.count(_HINT) == int(case["include"])
        finally:
            await agent.close()

    asyncio.run(run())


def test_readonly_completion_local_transcript_and_followup(monkeypatch):
    async def run():
        agent, client, peer, slow = _setup(monkeypatch, "windows", "drive", "inspect\n", "done 原答\n")
        await agent.start()
        try:
            await agent._run_utterance(bytes(640), local_transcript=_QUERY)
            assert not slow.calls
            assert [e["type"] for e in peer.sent].count("response.create") == 2
            assert not [e for e in client.messages if e["type"] == "computer.commands"]
            initial, followup = _texts(peer)
            assert _QUERY not in initial  # The voice text was used locally, not added to the uplink.
            assert _READONLY_HINT in initial and _READONLY_HINT in followup
            assert initial.count(_HINT) == 1 and _HINT not in followup
        finally:
            await agent.close()

    asyncio.run(run())


def test_readonly_completion_does_not_authorize_a_click_or_leak_into_next_turn(monkeypatch):
    async def run():
        agent, client, peer, slow = _setup(
            monkeypatch, "macos", "background", "click 400 400\ndone 已点击\n", "done 七\n"
        )
        await agent.start()
        try:
            for query in (_QUERY, "只读，告诉我当前页码。"):
                await agent._run_utterance(None, query, text_input=True)
            assert not slow.calls and agent.stats["readonly_blocks"] == 1
            assert not [e for e in client.messages if e["type"] == "computer.commands"]
            first, second = _texts(peer)
            assert first.count(_HINT) == 1 and _HINT not in second
        finally:
            await agent.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "goal,include", [(_QUERY, True), ("只读，请概括屏幕。", False), ("只读，帮我起草一份核对结果的说明。", False)]
)
def test_readonly_completion_existing_longform_request(monkeypatch, goal, include):
    async def run():
        agent, client, peer, slow = _setup(monkeypatch, "macos", "drive")
        query = goal + "请详细分析。"
        try:
            await agent.run_text_once(query)
            [request] = slow.calls
            assert not peer.sent
            assert len(request["images"]) == 1
            assert not [e for e in client.messages if e["type"] == "computer.commands"]
            messages = request["messages"]
            assert messages[-1].role == "user" and messages[-1].content.startswith(query)
            assert _HINT not in messages[-1].content
            assert agent.context.dialogue_history[-1].user_text == query
            assert messages[0].role == "system" and messages[0].content.count(_HINT) == int(include)
        finally:
            await agent.close()

    asyncio.run(run())


def test_late_native_completion_transcript_never_reissues_a_request(monkeypatch):
    async def run():
        peer = _NativeVadPeer(vad_replies=[{"transcript": _QUERY, "reply": f"done {_REPLY}\n"}])
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, dial):
            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn is not None and agent.turn.done())
            assert dial.await_count == 1 and client.answers == [_REPLY] and not client.commands
            assert _HINT not in str(peer.sent)
            assert not [e for e in peer.sent if e["type"] == "response.create"]

    asyncio.run(run())


@pytest.mark.parametrize(
    "options,include",
    [
        ({}, False),
        ({"verify_completion": None}, False),
        ({"verify_completion": False}, False),
        ({"verify_completion": 1}, False),
        ({"verify_completion": "true"}, False),
        ({"verify_completion": "false"}, False),
        ({"verify_completion": object()}, False),
        ({"verify_completion": True}, True),
    ],
    ids=["absent", "null", "false", "integer", "text-true", "text-false", "object", "true"],
)
def test_completion_flag_on_compatible_context(monkeypatch, options, include):
    async def run():
        peer = _NativeVadPeer(manual_replies=["done ok\n"])
        monkeypatch.setattr(qwen_realtime, "ws_connect", AsyncMock(return_value=peer))
        adapter = qwen_realtime.QwenRealtimeAdapter("offline")
        context = SimpleNamespace(system_prompt="offline", latest_recalled_frame=lambda: None, **options)
        try:
            chunks = [part async for part in adapter.stream_turn(context=context, frame=None, user_text=_QUERY)]
            assert chunks == ["done ok\n"]
            assert _texts(peer) == [f"{_QUERY}\n{_HINT}" if include else _QUERY]
            assert [event["type"] for event in peer.sent].count("response.create") == 1
        finally:
            await adapter.close()

    asyncio.run(run())
