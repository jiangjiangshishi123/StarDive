"""Regression tests for 0.99.8 general-purpose reasoning, length, prerequisite, and strategy-canvas fixes."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from freefall.config import Config
from freefall.live.qwen_direct import (
    _STRATEGY_ADVISOR_MAX_PER_TURN,
    _STRATEGY_ADVISOR_STRATEGY_COOLDOWN_S,
    _STRATEGY_ADVISOR_STRATEGY_MAX_PER_TURN,
    _STRATEGY_ADVISOR_SYSTEM_PROMPT,
    _STRATEGY_LOGIC_GAME_RE,
    QwenDirectLiveAgent,
)
from freefall.server.session import Session
from freefall.stardive.adapters.base import ModelSessionAdapter, TurnTelemetry
from freefall.stardive.dsl import ActionCommand
from freefall.stardive.slow_brain import (
    extract_explicit_char_count,
    has_prerequisite_before_terminal,
    needs_hires_screen_for_qa,
    select_reasoning_effort,
)
from freefall.types import Frame


def test_extract_explicit_char_count_arabic_and_chinese():
    assert extract_explicit_char_count("去飞书给刚哥发100字新年祝词") == 100
    assert extract_explicit_char_count("写一封500个字的新年邮件") == 500
    assert extract_explicit_char_count("帮我写够一百字") == 100
    assert extract_explicit_char_count("整理三百五十个字的总结") == 350
    assert extract_explicit_char_count("数一下是否有一百个字") == 100
    assert extract_explicit_char_count("写两千字的方案") == 2000
    # Short slogans (<30) or ordinal/currency numbers must not false-trigger.
    assert extract_explicit_char_count("写15字标题") is None
    assert extract_explicit_char_count("第100字改一下") is None
    assert extract_explicit_char_count("转账500元") is None


def test_has_prerequisite_before_terminal_and_reasoning_effort():
    assert has_prerequisite_before_terminal("你总结一个主题之后再发送") is True
    assert has_prerequisite_before_terminal("先补填标题再提交表单") is True
    assert has_prerequisite_before_terminal("先核对附件金额后再确认") is True
    assert has_prerequisite_before_terminal("Summarize a subject before sending") is True
    assert has_prerequisite_before_terminal("打开 Safari") is False
    assert has_prerequisite_before_terminal("点击确认按钮") is False

    # Multi-step goals (step 0 phrasing OR step_index >= 1), prerequisite-before-terminal, and char-count targets auto-upgrade to `xlow`.
    assert select_reasoning_effort("你总结一个主题之后再发送") == "xlow"
    assert select_reasoning_effort("去飞书给刚哥发100字新年祝词") == "xlow"
    assert select_reasoning_effort("订明天出发的去云南的高铁票") == "xlow"
    assert select_reasoning_effort("打开飞书给刚哥发消息") == "xlow"
    assert select_reasoning_effort("打开飞书", step_index=1) == "xlow"
    # Strategy/rule tasks remain `low`.
    assert select_reasoning_effort("玩斗地主，不许点提示，不能不出") == "low"
    # Ordinary single-step desktop actions on step 0 remain `none`.
    assert select_reasoning_effort("打开飞书") == "none"
    assert select_reasoning_effort("点击发送") == "none"


def test_hollow_action_done_catches_filter_select_and_display_claims():
    from freefall.stardive.focus_policy import looks_like_hollow_action_done

    assert looks_like_hollow_action_done("已为您筛选并显示3天后的高铁车次") is True
    assert looks_like_hollow_action_done("已选中明天出发的日期并展示结果") is True
    assert looks_like_hollow_action_done("已查询并更新列表") is True
    # Honest blockers stay allowed.
    assert looks_like_hollow_action_done("页面没有变化，未能切换到3天后的日期") is False


def test_needs_hires_screen_for_word_count_and_followup_rewrite():
    assert needs_hires_screen_for_qa("数一下是否有一百个字") is True
    assert needs_hires_screen_for_qa("帮我统计一下刚才发的消息够不够100字") is True
    assert needs_hires_screen_for_qa("把刚才那段写够一百字") is True
    assert needs_hires_screen_for_qa("帮我写一篇关于春天的800字散文") is False


def test_strategy_advisor_budget_and_prompt_invariants():
    assert _STRATEGY_ADVISOR_MAX_PER_TURN >= 4
    assert _STRATEGY_ADVISOR_STRATEGY_MAX_PER_TURN >= 10
    assert _STRATEGY_ADVISOR_STRATEGY_COOLDOWN_S <= 3.5
    assert _STRATEGY_LOGIC_GAME_RE.search("帮我玩斗地主，不许点提示")
    assert _STRATEGY_LOGIC_GAME_RE.search("继续出牌，不能不出")
    assert "灰显" in _STRATEGY_ADVISOR_SYSTEM_PROMPT
    assert "提示" in _STRATEGY_ADVISOR_SYSTEM_PROMPT
    assert "主题" in _STRATEGY_ADVISOR_SYSTEM_PROMPT


def test_short_draft_guard_blocks_underlength_body_and_allows_short_fields(tmp_path: Path):
    """End-to-end verification of the deterministic one-shot short-draft guard in QwenDirectLiveAgent."""
    short_greeting = (
        "刚哥，羊年大吉！祝您新的一年三阳开泰，事业蒸蒸日上，步步高升。"
        "愿您和家人身体健康，万事如意，财源广进，福寿安康。"
        "在羊年里，好运连连，平安喜乐，每一天都充满阳光和希望！"
    )
    assert len(short_greeting) == 83
    full_greeting = (
        "刚哥，羊年大吉！祝您在新的一年里三阳开泰、事业蒸蒸日上、步步高升，所有目标都能顺利达成。"
        "愿您和家人身体健康、万事如意、财源广进、福寿安康，工作顺心顺意、生活红红火火。"
        "新岁启封，愿好运连连、平安喜乐常伴左右，每一天都充满阳光、收获与希望！"
    )
    assert len(full_greeting) >= 110

    class _ScriptedAdapter(ModelSessionAdapter):
        arch = "realtime_ws"
        model = "qwen3.8-omni-flash-realtime"
        name = "stub:fast"

        def __init__(self, responses: list[str]) -> None:
            super().__init__()
            self._responses = list(responses)
            self.sent_texts: list[str] = []

        async def stream_turn(
            self, *, context, frame, user_text, audio_pcm=None, audio_wav=None, cancel_event=None, **_extra
        ):
            self.sent_texts.append(str(user_text or ""))
            text = self._responses.pop(0) if self._responses else 'done "ok"\n'
            self.last_telemetry = TurnTelemetry(
                model=self.model,
                arch=self.arch,
                audio_mode="text",
                raw_text=text,
                transcript="",
            )
            yield text

    async def _run() -> None:
        s = Session(Config(provider="fake", data_dir=str(tmp_path)))
        s.mode = "drive"
        s.state = {"frontmost_app": "Feishu", "focused_element": {"role": "AXTextArea", "title": "消息输入"}}
        frame = Frame(seq=1, t=1.0, jpeg=b"\xff\xd8\xff\xe0img", width=1088, height=704, display=1, meta={"meta_received": True})
        s.ring.push(frame, seq=1)

        adapter = _ScriptedAdapter(
            [
                f'type "{short_greeting}"\n',
                f'type "{full_greeting}"\n',
                'done "已发给刚哥 100 字新年祝词"\n',
            ]
        )
        agent = QwenDirectLiveAgent(s, spec="offline", adapter=adapter, max_steps=6)
        agent._latest_frame = frame

        typed_dispatched: list[str] = []

        async def _fake_dispatch(cmd: ActionCommand, raw_frame: Frame, frame_ts: float, **kw: Any) -> tuple[str, str]:
            if cmd.verb == "type":
                typed_dispatched.append(str(cmd.args.get("text") or ""))
                return "field_value_verified", "observe"
            if cmd.verb == "done":
                return "done", "done"
            return "ok", "observe"

        agent._dispatch_dsl = _fake_dispatch  # type: ignore[method-assign]

        # Run a typed turn requesting 100 chars: the 83-char draft MUST be intercepted once before dispatch,
        # nudging the model to expand, and the 110+ char draft MUST dispatch cleanly!
        await agent._run_utterance(None, "给刚哥发100字新年祝词", text_input=True)
        assert typed_dispatched == [full_greeting]
        assert any("字数不足未输入" in txt and "83" in txt for txt in adapter.sent_texts)
        assert any("[思考档位:xlow]" in txt for txt in adapter.sent_texts)

        await agent.close()

    asyncio.run(_run())


def test_fullscreen_no_change_done_guard_blocks_false_success_popup(tmp_path: Path):
    """After >= 2 `dispatched_no_visual_change` clicks with zero visual progress, claiming done on full-screen is intercepted."""

    class _ScriptedAdapter(ModelSessionAdapter):
        arch = "realtime_ws"
        model = "qwen3.8-omni-flash-realtime"
        name = "stub:fast"

        def __init__(self, responses: list[str]) -> None:
            super().__init__()
            self._responses = list(responses)
            self.sent_texts: list[str] = []

        async def stream_turn(
            self, *, context, frame, user_text, audio_pcm=None, audio_wav=None, cancel_event=None, **_extra
        ):
            self.sent_texts.append(str(user_text or ""))
            text = self._responses.pop(0) if self._responses else 'done "页面没有变化，未能切换日期"\n'
            self.last_telemetry = TurnTelemetry(
                model=self.model,
                arch=self.arch,
                audio_mode="text",
                raw_text=text,
                transcript="",
            )
            yield text

    async def _run() -> None:
        s = Session(Config(provider="fake", data_dir=str(tmp_path)))
        s.mode = "drive"
        frame = Frame(seq=1, t=1.0, jpeg=b"\xff\xd8\xff\xe0img", width=1088, height=704, display=1, meta={"meta_received": True})
        s.ring.push(frame, seq=1)

        adapter = _ScriptedAdapter(
            [
                "click 420 260\n",
                "click 425 262\n",
                'done "已为您切换到3天后的高铁车次并显示结果"\n',
                'done "页面没有变化，未能切换到3天后的日期"\n',
            ]
        )
        agent = QwenDirectLiveAgent(s, spec="offline", adapter=adapter, max_steps=6)
        agent._latest_frame = frame

        async def _fake_dispatch(cmd: ActionCommand, raw_frame: Frame, frame_ts: float, **kw: Any) -> tuple[str, str]:
            if cmd.verb == "click":
                return "dispatched_no_visual_change", "observe"
            if cmd.verb == "done":
                return "done", "done"
            return "ok", "observe"

        agent._dispatch_dsl = _fake_dispatch  # type: ignore[method-assign]
        await agent._run_utterance(None, "切换到3天之后的高铁", text_input=True)
        assert any("dispatched_no_visual_change" in txt and "严禁声称已完成" in txt for txt in adapter.sent_texts)
        await agent.close()

    asyncio.run(_run())
