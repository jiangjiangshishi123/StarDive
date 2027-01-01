"""Shared status checks must block actual input even when the model ignores the hint."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

import brain_host
from freefall import instant
from freefall.live.qwen_direct import _READONLY_HINT, QwenDirectLiveAgent
from freefall.live.qwen_native_vad import analyze_fragment_safety
from freefall.stardive.fast_lane import match_fast_lane
from freefall.stardive.intent import has_desktop_action_intent, is_readonly_intent
from test_qwen_live_text_input import _make_session, _StubAdapter

_CASES = json.loads(
    (Path(__file__).resolve().parents[1] / "protocol/client-contract/readonly_review_cases.json").read_text("utf-8")
)


@pytest.mark.parametrize("text", _CASES["review"])
def test_no_action_review_treats_status_and_goal_as_evidence(text):
    assert is_readonly_intent(text)
    assert analyze_fragment_safety(text)[0]


@pytest.mark.parametrize(("text", "readonly", "desktop_action"), _CASES["mouse_scope"])
def test_mouse_restriction_keeps_keyboard_requests_and_existing_gates(text, readonly, desktop_action):
    assert is_readonly_intent(text) is readonly
    assert analyze_fragment_safety(text)[0] is readonly
    assert has_desktop_action_intent(text) is desktop_action


@pytest.mark.parametrize("text", _CASES["normal"])
def test_local_negations_and_conditional_writes_keep_normal_gates(text):
    assert not is_readonly_intent(text)
    assert not analyze_fragment_safety(text)[0]


@pytest.mark.parametrize(
    "parts",
    [
        ("只核", "对是否已提", "交，不要执", "行。"),
        ("僅判斷是否完成，不要執", "行。目標是填入文字並提交。"),
        ("Only check whether the window is open.", "Do not", "take any action."),
        ("Read-", "only: did they click Submit?"),
        ("Is the window open? Don", "’t do anything."),
    ],
)
def test_split_voice_review_keeps_no_input(parts):
    assert analyze_fragment_safety(*parts)[0]


@pytest.mark.parametrize("platform", ["macos", "windows"])
@pytest.mark.parametrize("mode", ["drive", "background"])
def test_readonly_review_never_reaches_local_command_matcher(monkeypatch, platform, mode):
    def unexpected_match(*args, **kwargs):
        pytest.fail("read-only turns must stop before matching a local shortcut")

    monkeypatch.setattr(instant, "match", unexpected_match)
    intent, _ = match_fast_lane(
        "只检查是否已经选择了第一项，不要执行。", mode=mode, platform=platform, app=None, last_scroll=None
    )
    assert intent is None


@pytest.mark.parametrize("platform", ["macos", "windows"])
@pytest.mark.parametrize("mode", ["drive", "background"])
@pytest.mark.parametrize("voice", [False, True], ids=["text", "voice"])
def test_review_blocks_model_input_and_does_not_leak_to_next_turn(monkeypatch, platform, mode, voice):
    async def run():
        brain_host.as_brain_host(monkeypatch, platform)
        session, ws = _make_session(monkeypatch, mode=mode)
        session.platform = platform
        adapter = _StubAdapter(["click 500 500\ntype sample\ndone ok\n", "click 500 500\n", "done ok\n"])
        agent = QwenDirectLiveAgent(session, adapter=adapter, speak=False, db_path=":memory:")
        review = "仅核实当前状态，不要执行。目标是选择一项并保存。"
        try:
            if voice:
                session.live = agent
                await agent.start()
                await agent._run_utterance(bytes(960), local_transcript=review)
            else:
                session._qwen_text_agent = agent
                await agent.run_text_once(review)
            assert not [m for m in ws.messages if m["type"] == "computer.commands"]
            assert agent.stats["commands_dispatched"] == 0
            assert agent.stats["readonly_blocks"] >= 1
            if not voice:
                assert _READONLY_HINT in adapter.turn_texts[0]

            action = "不要点击取消，点击确定。"
            if voice:
                await agent._run_utterance(bytes(960), local_transcript=action)
            else:
                await agent.run_text_once(action)
            commands = [c for m in ws.messages if m["type"] == "computer.commands" for c in m["data"]["cmds"]]
            assert [c["line"] for c in commands] == ["click 640 400"]
            assert not commands[0].get("readonly_mode")
        finally:
            await session.close()

    asyncio.run(run())


def test_completed_native_voice_review_blocks_a_proposed_click(monkeypatch):
    pytest.importorskip("numpy")
    from test_qwen_native_vad import VOICE, _native_live, _NativeVadPeer, _until

    async def run():
        peer = _NativeVadPeer(
            vad_replies=[{"transcript": "請核對是否已提交，不要操作。", "reply": "click 500 500\ndone ok\n"}]
        )
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, _dial):
            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn is not None and agent.turn.done())
            assert not client.commands
            assert agent.stats["readonly_blocks"] >= 1

    asyncio.run(run())
