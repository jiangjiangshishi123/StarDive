"""Regression tests for Brain-side 0.99.7 integration fixes:

1. Visual Strategy Advisor failover (Qwen4 -> Doubao), raised 1200 max_tokens / 10s timeout,
   and zero leaked `Task exception was never retrieved` tracebacks on timeout/error.
2. Managed Raixis Web Search integration in QwenDirectLiveAgent (real-time lookup streaming,
   fallback formatting, insufficient_credits notice, transient fallback, desktop non-hijack,
   offline non-invocation).
3. `frame_held` post-hold recovery wait and non-silent voice feedback in QwenNativeVadDuplex.
4. Alternating toggle-button loop advisor trigger, WS-pruning/compaction `avoid_toggles_summary`
   persistence, and continuation-turn `hollow_done_retry` recovery.
5. 1-shot `roi_coord_frame_mismatch` promotion and search-shortcut hints.
"""

from __future__ import annotations

import asyncio
import gc
import io
import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

from PIL import Image

from freefall.config import Config
from freefall.live.qwen_direct import (
    _ROI_AUTO_FOCUS_HINT,
    _ROI_LOCAL_NO_CHANGE_HINT,
    _STRATEGY_ADVISOR_MAX_TOKENS,
    _STRATEGY_ADVISOR_TIMEOUT_S,
    QwenDirectLiveAgent,
    _no_visual_change_hint,
)
from freefall.live.qwen_native_vad import _BLOCKED_REJECT_COOLDOWN_S, NativeVoiceTurn, QwenNativeVadDuplex
from freefall.providers.base import ProviderError
from freefall.server.session import Session
from freefall.stardive.adapters.base import ModelSessionAdapter, TurnTelemetry
from freefall.stardive.adapters.qwen_realtime import QwenRealtimeAdapter, _sanitize_snapshot_for_roi, _WsTurn
from freefall.stardive.audio_gate import AudioGate
from freefall.stardive.dsl import ActionCommand
from freefall.stardive.focus_policy import looks_like_done_refusal_or_blocker
from freefall.stardive.progress import TaskProgress
from freefall.stardive.web_search import WebSearchItem, WebSearchResponse
from freefall.types import Frame


def _jpeg(color: tuple[int, int, int] = (40, 80, 120), size: tuple[int, int] = (640, 400)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def _frame(seq: int = 1, t: float = 1.0, color: tuple[int, int, int] = (40, 80, 120)) -> Frame:
    return Frame(
        seq=seq,
        t=t,
        jpeg=_jpeg(color=color),
        width=640,
        height=400,
        meta={"display": 1, "scale": 1, "meta_received": True},
    )


class _RecordingWS:
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []
        self.session: Session | None = None
        self.commands: list[str] = []

    async def send(self, raw: Any) -> None:
        msg = json.loads(raw) if isinstance(raw, str) else {"binary": len(raw)}
        self.messages.append(msg)
        if msg.get("type") == "computer.commands" and self.session is not None:
            for item in (msg.get("data") or {}).get("cmds") or []:
                line = str(item.get("line", ""))
                self.commands.append(line)
                now = self.session.clock.now()
                self.session.resolve(item["cmd_id"], {"ok": True, "at": now, "observed": {"via": "hid-events"}})

    def agent_replies(self) -> list[str]:
        out: list[str] = []
        for msg in self.messages:
            if msg.get("type") == "say":
                out.append(str((msg.get("data") or {}).get("text", "")))
            elif msg.get("type") == "live.transcript":
                d = msg.get("data") or {}
                if d.get("role") == "agent" and d.get("final"):
                    out.append(str(d.get("text", "")))
        return out


class _ScriptedStubAdapter(ModelSessionAdapter):
    arch = "http_stateless"

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls: list[str] = []
        self.last_telemetry = TurnTelemetry(model="qwen-stub", arch="http_stateless", audio_mode="none")
        self._ws_pruned_items = 0

    async def stream_turn(
        self,
        *,
        context,
        frame,
        user_text: str = "",
        audio_pcm: bytes | None = None,
        cancel_event: asyncio.Event | None = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        self.calls.append(user_text)
        self.last_telemetry = TurnTelemetry(
            model="qwen-stub",
            arch="http_stateless",
            audio_mode="none",
            input_tokens=100,
            output_tokens=20,
        )
        reply = self._replies.pop(0) if self._replies else "done ok\n"
        yield reply

    async def close(self, *, abort: bool = False) -> None:
        return None


def _make_session(ws: _RecordingWS, *, provider: str = "fake:scripted") -> Session:
    s = Session(Config(stt="none", provider=provider), ws)
    ws.session = s
    s.owner = True
    s.owner_proof = "verified"
    s.mode = "drive"
    s.modes.add("drive")
    s.capture_mode = "screen"
    s.displays = {1: {"id": 1, "width_pt": 640, "height_pt": 400, "scale": 1, "origin": [0, 0]}}
    s.ring.push(_frame(seq=1, t=1.0))
    return s


# ---------------------------------------------------------------------------
# Item 1: Visual Strategy Advisor failover + 1200 max_tokens + zero task leak
# ---------------------------------------------------------------------------


def test_visual_strategy_advisor_failover_and_zero_leaked_task_exceptions(monkeypatch):
    assert _STRATEGY_ADVISOR_MAX_TOKENS == 1200
    assert _STRATEGY_ADVISOR_TIMEOUT_S == 10.0

    async def run():
        loop = asyncio.get_running_loop()
        unhandled: list[dict[str, Any]] = []
        prev_handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda _l, ctx: unhandled.append(ctx))

        ws = _RecordingWS()
        s = _make_session(ws)
        agent = QwenDirectLiveAgent(s, adapter=_ScriptedStubAdapter([]), db_path=":memory:")
        seen_calls: list[tuple[str, int, str | None]] = []

        class _FailingPrimary:
            name = "raixis:qwen4-35b-a3b"
            supports_images = True

            async def stream(self, messages, *, images=(), max_tokens=256, reasoning_effort=None):
                seen_calls.append((self.name, max_tokens, reasoning_effort))
                raise ProviderError("Raixis did not return a complete response")
                yield ""  # pragma: no cover

        class _WorkingFallback:
            name = "raixis:doubao-seed-2-2-turbo"
            supports_images = True

            async def stream(self, messages, *, images=(), max_tokens=256, reasoning_effort=None):
                seen_calls.append((self.name, max_tokens, reasoning_effort))
                yield "1) 当前已切至卫星视图。\n2) click 620 410\n3) 避开左下角图层切换按钮。"

        class _HangingTimeoutPrimary:
            name = "raixis:qwen4-35b-a3b"
            supports_images = True

            async def stream(self, messages, *, images=(), max_tokens=256, reasoning_effort=None):
                seen_calls.append((self.name, max_tokens, reasoning_effort))
                try:
                    await asyncio.sleep(5.0)
                finally:
                    # Simulate a stream raising during cleanup if not cleanly awaited.
                    pass
                yield ""  # pragma: no cover

        class _EmptyPrimary:
            name = "raixis:qwen4-35b-a3b"
            supports_images = True

            async def stream(self, messages, *, images=(), max_tokens=256, reasoning_effort=None):
                seen_calls.append((self.name, max_tokens, reasoning_effort))
                yield "   "

        try:
            # Offline guard: stub adapter without explicit slow_provider returns [].
            assert agent._resolve_visual_advisors() == []

            # Case A: Primary raises ProviderError -> automatic failover to Doubao fallback with max_tokens=1200.
            monkeypatch.setattr(agent, "_resolve_visual_advisors", lambda: [_FailingPrimary(), _WorkingFallback()])
            advice = await agent._consult_visual_strategy_advisor(
                goal_text="找红色热气球",
                frame=_frame(seq=2, t=2.0),
                reason="toggle_loop",
            )
            assert "[策略顾问建议]" in advice
            assert "click 620 410" in advice
            assert agent.stats["strategy_advisor_calls"] == 1
            assert seen_calls == [
                ("raixis:qwen4-35b-a3b", 1200, "low"),
                ("raixis:doubao-seed-2-2-turbo", 1200, "low"),
            ]

            # Case B: the primary used the entire round. Reap it without starting another request.
            seen_calls.clear()
            import freefall.live.qwen_direct as qd_mod

            monkeypatch.setattr(qd_mod, "_STRATEGY_ADVISOR_TIMEOUT_S", 0.05)
            monkeypatch.setattr(
                agent,
                "_resolve_visual_advisors",
                lambda: [_HangingTimeoutPrimary(), _WorkingFallback()],
            )
            advice2 = await agent._consult_visual_strategy_advisor(
                goal_text="找红色热气球",
                frame=_frame(seq=3, t=3.0),
                reason="watchdog:stall",
            )
            assert advice2 == ""
            assert seen_calls == [("raixis:qwen4-35b-a3b", 1200, "low")]
            assert agent.stats["strategy_advisor_calls"] == 1
            monkeypatch.setattr(qd_mod, "_STRATEGY_ADVISOR_TIMEOUT_S", 10.0)

            # Case C: Primary emits empty text -> automatic failover to Doubao fallback.
            seen_calls.clear()
            monkeypatch.setattr(agent, "_resolve_visual_advisors", lambda: [_EmptyPrimary(), _WorkingFallback()])
            advice3 = await agent._consult_visual_strategy_advisor(
                goal_text="找红色热气球",
                frame=_frame(seq=4, t=4.0),
                reason="toggle_loop",
            )
            assert "[策略顾问建议]" in advice3
            assert len(seen_calls) == 2

            await asyncio.sleep(0.02)
            gc.collect()
            await asyncio.sleep(0.01)
            assert unhandled == [], f"leaked task exceptions: {unhandled}"
        finally:
            loop.set_exception_handler(prev_handler)
            await agent.close()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Item 2: Managed Web Search integration in QwenDirectLiveAgent
# ---------------------------------------------------------------------------


def test_web_search_integration_streaming_fallback_credits_and_desktop_isolation():
    async def run():
        search_calls: list[tuple[str, str]] = []
        slow_calls: list[dict[str, Any]] = []

        class _FakeSlowProvider:
            name = "raixis:qwen4-35b-a3b"
            supports_images = True

            async def stream(self, messages, *, images=(), max_tokens=2400, reasoning_effort=None):
                slow_calls.append({"messages": list(messages), "images": tuple(images), "max_tokens": max_tokens})
                yield "今日热点（来源：科技日报，2027-01-02）：新一代多模态模型发布。"

        async def _ok_search(query: str, *, freshness: str = "oneDay", timeout_s: float = 10.0) -> WebSearchResponse:
            search_calls.append((query, freshness))
            return WebSearchResponse(
                ok=True,
                provider="bocha",
                query=query,
                freshness=freshness,
                credits_charged=1,
                results=(
                    WebSearchItem(
                        title="新一代多模态模型发布",
                        url="https://news.example.com/ai",
                        snippet="今日发布新一代多模态实时交互模型。",
                        site_name="科技日报",
                        published_at="2027-01-02",
                    ),
                ),
            )

        # 1. Pure real-time web lookup streams sourced Chinese answer directly with zero GUI commands.
        ws1 = _RecordingWS()
        s1 = _make_session(ws1)
        ad1 = _ScriptedStubAdapter(["open 浏览器\n"])
        ag1 = QwenDirectLiveAgent(
            s1,
            adapter=ad1,
            db_path=":memory:",
            slow_provider=_FakeSlowProvider(),
            web_search_fn=_ok_search,
        )
        await ag1.start()
        try:
            await ag1._run_utterance(None, "查一下今天的新闻", text_input=True)
            assert ws1.commands == []
            assert ad1.calls == []  # Fast brain never had to touch the desktop
            assert len(search_calls) == 1
            assert search_calls[0][1] == "oneDay"
            assert len(slow_calls) == 1
            assert slow_calls[0]["images"] == ()  # frame=None, allow_screen=False
            assert "[实时联网搜索结果" in slow_calls[0]["messages"][-1].content
            assert ag1.stats["web_search_turns"] == 1
            assert any("新一代多模态模型发布" in r for r in ws1.agent_replies())
        finally:
            await ag1.close()

        # 2. Slow-brain unavailable -> gracefully emits clean formatted summary directly, zero GUI commands.
        ws2 = _RecordingWS()
        s2 = _make_session(ws2)
        ad2 = _ScriptedStubAdapter(["open 浏览器\n"])
        ag2 = QwenDirectLiveAgent(s2, adapter=ad2, db_path=":memory:", web_search_fn=_ok_search)
        await ag2.start()
        try:
            await ag2._run_utterance(None, "今天北京天气怎么样", text_input=True)
            assert ws2.commands == []
            assert ad2.calls == []
            assert ag2.stats["web_search_turns"] == 1
            assert any("以下为实时联网搜索结果" in r and "科技日报" in r for r in ws2.agent_replies())
        finally:
            await ag2.close()

        # 3. insufficient_credits -> exact plain-Chinese notice, zero GUI commands.
        async def _no_credits_search(query: str, *, freshness: str = "oneDay", timeout_s: float = 10.0):
            return WebSearchResponse(ok=False, provider="raixis", query=query, error="insufficient_credits")

        ws3 = _RecordingWS()
        s3 = _make_session(ws3)
        ad3 = _ScriptedStubAdapter(["open 浏览器\n"])
        ag3 = QwenDirectLiveAgent(s3, adapter=ad3, db_path=":memory:", web_search_fn=_no_credits_search)
        await ag3.start()
        try:
            await ag3._run_utterance(None, "今天有什么热点", text_input=True)
            assert ws3.commands == []
            assert ad3.calls == []
            assert ws3.agent_replies()[-1] == "积分不足，无法使用实时联网搜索，请充值后再试。"
        finally:
            await ag3.close()

        # 4. Transient error -> falls back gracefully to normal fast-brain path.
        async def _transient_err_search(query: str, *, freshness: str = "oneDay", timeout_s: float = 10.0):
            return WebSearchResponse(ok=False, provider="raixis", query=query, error="timeout")

        ws4 = _RecordingWS()
        s4 = _make_session(ws4)
        ad4 = _ScriptedStubAdapter(["done 当前无法联网查询，您可以打开浏览器查看。\n"])
        ag4 = QwenDirectLiveAgent(s4, adapter=ad4, db_path=":memory:", web_search_fn=_transient_err_search)
        await ag4.start()
        try:
            await ag4._run_utterance(None, "今天有什么热点", text_input=True)
            assert len(ad4.calls) == 1
            assert ag4.stats["web_search_turns"] == 0
        finally:
            await ag4.close()

        # 5. Browser/desktop action requests MUST NOT be hijacked by web search.
        hijack_calls: list[str] = []

        async def _spy_search(query: str, *, freshness: str = "oneDay", timeout_s: float = 10.0):
            hijack_calls.append(query)
            return await _ok_search(query, freshness=freshness, timeout_s=timeout_s)

        ws5 = _RecordingWS()
        s5 = _make_session(ws5)
        ad5 = _ScriptedStubAdapter(["open 浏览器\n", "done 已打开浏览器\n"])
        ag5 = QwenDirectLiveAgent(s5, adapter=ad5, db_path=":memory:", web_search_fn=_spy_search)
        await ag5.start()
        try:
            await ag5._run_utterance(None, "打开浏览器搜今天的新闻", text_input=True)
            assert hijack_calls == []
            assert len(ad5.calls) >= 1
        finally:
            await ag5.close()

        # 6. Offline/stub session without explicit web_search_fn NEVER attempts live HTTP search.
        ws6 = _RecordingWS()
        s6 = _make_session(ws6)
        ag6 = QwenDirectLiveAgent(s6, adapter=_ScriptedStubAdapter([]), db_path=":memory:")
        assert ag6._can_use_web_search() is False
        await ag6.close()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Item 3: `frame_held` post-hold recovery & non-silent voice feedback
# ---------------------------------------------------------------------------


def test_frame_held_post_hold_wait_recovers_and_never_silently_swallows():
    assert _BLOCKED_REJECT_COOLDOWN_S == 2.5

    async def run():
        # Case A: frames_held already cleared, waiting for post-hold fresh frame -> frame arrives within 0.45s -> proceeds!
        ws_a = _RecordingWS()
        s_a = _make_session(ws_a)
        s_a.note_frames_held("password")
        s_a.note_frames_held(None)  # frames_held is None, but s_a.frame_hold() is STILL not None until post-hold frame!
        assert s_a.frames_held is None
        assert s_a.frame_hold() is not None

        rejected_a: list[str] = []
        discarded_a: list[str] = []

        class _StubAgent:
            def __init__(self, session: Session) -> None:
                self.s = session
                self._latest_frame = None
                self._pending_confirm = None
                self._pending_ask_options: list[str] = []
                self._takeover_paused = False
                self._checkpoint_paused = False
                self._busy = False
                self._active_turn = None
                self._queue: asyncio.Queue = asyncio.Queue()
                self._memory_revoked = False
                self._closed = False
                self.idle_disconnect_s = 30.0
                self.adapter = SimpleNamespace(arch="realtime_ws", _ws=None)

            def _authority_block_reason(self, authority) -> str | None:
                scope, start_gen, held_at_start = authority
                if held_at_start or self.s.frames_held is not None or self.s._frame_generation != start_gen:
                    return "frame_held"
                return None

            async def _reject_blocked(self, reason: str) -> None:
                rejected_a.append(reason)

        from freefall.live.speaker_lock import SpeakerExecutionLock

        ag_a = _StubAgent(s_a)
        nv_a = QwenNativeVadDuplex(ag_a, SpeakerExecutionLock("sid-a", None), AudioGate())
        nv_a.speaker = SimpleNamespace(can_upload=lambda *_a, **_kw: False)  # stop cleanly right after frame_hold check

        async def _rec_discard_a(c, reason):
            discarded_a.append(reason)

        nv_a._discard = _rec_discard_a  # type: ignore[method-assign]
        turn_a = NativeVoiceTurn(
            authority=(("drive", 1, ()), s_a._frame_generation, False),
            key=(1, "1"),
            onset_ts=1.0,
            barge_in=False,
        )
        nv_a.current = turn_a

        async def _push_post_hold_frame():
            await asyncio.sleep(0.08)
            post = _frame(seq=2, t=2.0)
            post.meta["hold_generation"] = s_a._frame_generation
            s_a.ring.push(post)

        pusher = asyncio.create_task(_push_post_hold_frame())
        try:
            await nv_a._maybe_start_upload(turn_a, pad_trailing_silence=True)
        finally:
            await pusher
        assert s_a.frame_hold() is None
        assert rejected_a == []
        assert discarded_a == []
        assert not turn_a.blocked

        # Case B: frames_held cleared, NO post-hold frame arrives within 0.45s -> emits `_reject_blocked("frame_held")`,
        # NEVER silently swallowed into `not_authorized`!
        ws_b = _RecordingWS()
        s_b = _make_session(ws_b)
        s_b.note_frames_held("password")
        s_b.note_frames_held(None)
        assert s_b.frames_held is None and s_b.frame_hold() is not None

        rejected_b: list[str] = []
        discarded_b: list[str] = []
        ag_b = _StubAgent(s_b)

        async def _reject_b(reason: str) -> None:
            rejected_b.append(reason)

        ag_b._reject_blocked = _reject_b  # type: ignore[method-assign]
        nv_b = QwenNativeVadDuplex(ag_b, SpeakerExecutionLock("sid-b", None), AudioGate())

        async def _rec_discard_b(c, reason):
            discarded_b.append(reason)
            if nv_b.current is c:
                nv_b.current = None

        nv_b._discard = _rec_discard_b  # type: ignore[method-assign]
        turn_b = NativeVoiceTurn(
            authority=(("drive", 1, ()), s_b._frame_generation, False),
            key=(1, "2"),
            onset_ts=1.0,
            barge_in=False,
        )
        nv_b.current = turn_b
        await nv_b._maybe_start_upload(turn_b, pad_trailing_silence=True)
        assert turn_b.blocked == "frame_held"
        assert discarded_b == ["frame_held"]
        assert rejected_b == ["frame_held"]

        # Case C: clearing frames_held via Session.note_frames_held(None) resets `_last_blocked_reject` cooldown.
        s_b.live = SimpleNamespace(native_vad=nv_b)
        assert nv_b._last_blocked_reject is not None
        s_b.note_frames_held(None)
        assert nv_b._last_blocked_reject is None

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Item 4: Toggle loop advisor + pruning persistence + continuation hollow_done
# ---------------------------------------------------------------------------


def test_toggle_loop_triggers_advisor_persists_across_pruning_and_continuation_hollow_done():
    async def run():
        # 1. ContextManager.live_snapshot and _sanitize_snapshot_for_roi preserve avoid_toggles_summary
        ws = _RecordingWS()
        s = _make_session(ws)
        advisor_reasons: list[tuple[str, str]] = []
        adapter = _ScriptedStubAdapter(
            [
                "click 80 900\n",
                "click 160 880\n",
                "click 80 900\n",
                "click 160 880\n",  # triggers toggle_loop!
                "click 500 500\n",  # step after toggle_loop (advisor + pruning!)
                "done 已找到红色热气球。\n",
            ]
        )
        agent = QwenDirectLiveAgent(s, adapter=adapter, db_path=":memory:", enable_roi_guard=False, heartbeat_s=0.05)

        async def _fake_advisor(*, goal_text, frame, reason, avoid_summary="", **kwargs):
            advisor_reasons.append((reason, avoid_summary))
            # Simulate WS pruning right before next step so pruning-persistence path is exercised too!
            adapter._ws_pruned_items += 4
            return "[策略顾问建议]\n1) 已在卫星视图。\n2) 请点击地图中央寻找红色热气球。\n3) 避开左下角图层开关。"

        agent._consult_visual_strategy_advisor = _fake_advisor  # type: ignore[method-assign]

        # Force alternating toggle pattern: clicks at (80, 900) change screen (popup), clicks at (160, 880) return no_visual_change
        orig_dispatch = agent._dispatch_dsl

        async def _sim_dispatch(cmd: ActionCommand, *args, **kwargs):
            if cmd.verb == "click":
                x = int(cmd.args["x"])
                if x < 120:
                    nxt = _frame(seq=s.ring.seq + 1, t=s.clock.now() + 0.05, color=(150, 40, 40))
                    s.ring.push(nxt)
                    agent._last_action_pixel_changed = True
                    agent._last_action_strong_visual_evidence = True
                    return "dispatched_check_new_frame", "continue"
                if x < 200:
                    agent._last_action_pixel_changed = False
                    agent._last_action_strong_visual_evidence = False
                    return "dispatched_no_visual_change", "observe"
                nxt = _frame(seq=s.ring.seq + 1, t=s.clock.now() + 0.05, color=(40, 180, 60))
                s.ring.push(nxt)
                agent._last_action_pixel_changed = True
                agent._last_action_strong_visual_evidence = True
                return "dispatched_check_new_frame", "continue"
            return await orig_dispatch(cmd, *args, **kwargs)

        agent._dispatch_dsl = _sim_dispatch  # type: ignore[method-assign]
        await agent.start()
        try:
            await agent._run_utterance(None, "切换卫星视图并找红色热气球", text_input=True)
            assert any(r == "toggle_loop" for r, _ in advisor_reasons), f"expected toggle_loop advisor: {advisor_reasons}"
            assert any("已反复点击无效的切换区域" in av for _, av in advisor_reasons)
            assert any("[策略顾问建议]" in call for call in adapter.calls)
            assert any("已反复点击无效的切换区域" in call for call in adapter.calls)
        finally:
            await agent.close()

        # 2. Verify ContextManager.live_snapshot + _sanitize_snapshot_for_roi include Avoid toggles cleanly
        ws_snap = _RecordingWS()
        s_snap = _make_session(ws_snap)
        ag_snap = QwenDirectLiveAgent(s_snap, adapter=_ScriptedStubAdapter([]), db_path=":memory:")
        try:
            ag_snap.context.set_avoid_toggles_summary(
                "已反复点击无效的切换区域（严禁再点，先核对目标状态并推进下一步）：(80, 900)、(160, 880)"
            )
            snap = ag_snap.context.live_snapshot(include_compacted=True, include_history_index=True)
            assert "Avoid toggles: 已反复点击无效的切换区域" in snap
            assert "(80, 900)" in snap
            roi_snap = _sanitize_snapshot_for_roi(snap)
            assert "Avoid toggles: 已反复点击无效的切换区域" in roi_snap
            assert "(80, 900)" not in roi_snap and "[整屏坐标已省略]" in roi_snap
        finally:
            await ag_snap.close()

        # 3. Continuation turn (`turn=2`, "继续") after prior turn acted & paused (`stuck`) must NOT falsely trip
        # `hollow_done_retry` into `outcome=incomplete` when describing prior achieved state or negative findings.
        assert looks_like_done_refusal_or_blocker("当前画面中没有看到红色热气球") is True
        assert looks_like_done_refusal_or_blocker("地图上没找到红色热气球") is True
        assert looks_like_done_refusal_or_blocker("目前未发现红色热气球") is True

        ws_c = _RecordingWS()
        s_c = _make_session(ws_c)
        ad_c = _ScriptedStubAdapter(
            [
                "done 已经切换到卫星视图，但当前地图区域显示的是居民楼，没有看到红色热气球。\n",
            ]
        )
        ag_c = QwenDirectLiveAgent(s_c, adapter=ad_c, db_path=":memory:", enable_roi_guard=False, heartbeat_s=0.05)
        await ag_c.start()
        try:
            ag_c.context.queue_goal("切到卫星视图找红色热气球", "paused", source="text")
            ag_c._checkpoint_paused = True
            ag_c._paused_goal_acted = True
            ag_c._pending_ask_options = ["继续"]
            await ag_c._run_utterance(None, "继续", text_input=True)
            # Delivered directly on step 0 without hollow_done_retry loop or overwriting reply!
            assert len(ad_c.calls) == 1
            replies = ws_c.agent_replies()
            assert len(replies) == 1
            assert "已经切换到卫星视图" in replies[0]
            assert "本轮未实际执行任何桌面操作" not in replies[0]
        finally:
            await ag_c.close()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Item 5.3: Search-shortcut hints on click no_visual_change / click_loop
# ---------------------------------------------------------------------------


def test_search_shortcut_hints_present_on_no_visual_change_and_click_loop():
    click_hint = _no_visual_change_hint(ActionCommand("click", {"x": 200, "y": 50}, raw="click 200 50"))
    for hint in (click_hint, _ROI_AUTO_FOCUS_HINT, _ROI_LOCAL_NO_CHANGE_HINT):
        assert "cmd+k" in hint and "ctrl+k" in hint
        assert "cmd+f" in hint and "ctrl+f" in hint

    prog = TaskProgress()
    f = _jpeg()
    cmd = ActionCommand("click", {"x": 200, "y": 50}, raw="click 200 50")
    prog.observe_click(cmd, frame_jpeg=f, frame_w=640, frame_h=400, receipt="dispatched_no_visual_change", failed=False)
    prog.observe_click(cmd, frame_jpeg=f, frame_w=640, frame_h=400, receipt="dispatched_no_visual_change", failed=False)
    loop_hint = prog.next_hint(f)
    assert "cmd+k" in loop_hint and "ctrl+k" in loop_hint


# ---------------------------------------------------------------------------
# Doudizhu 0.99.6 regressions: combo/board full-screen, inter-click refresh,
# repeated combo_aborted rescue, and static wait_loop sticky_roi escape
# ---------------------------------------------------------------------------


def test_doudizhu_combo_fullscreen_interclick_refresh_combo_abort_and_wait_loop_escape():
    from freefall.server.session import HEADER

    async def run():
        # 1. Board/card game `combo` requests full-screen high-res (`region=None`), NEVER narrow `551x290` crop!
        holder1: list[Session | None] = [None]
        frame_reqs1: list[dict[str, Any]] = []
        dispatched_seqs: list[int | None] = []

        class _GameWS:
            async def send(self, raw: str) -> None:
                msg = json.loads(raw)
                s = holder1[0]
                if s is None:
                    return
                mtype = msg.get("type")
                if mtype == "frame.request":
                    req = dict(msg.get("data") or {})
                    frame_reqs1.append(req)
                    reg = req.get("region")
                    nseq = max(s.ring.seq, s.roi_ring.seq) + 1
                    ts = s.clock.now() + 0.01
                    w, h = (992, 640) if reg else (1376, 896)
                    s.media(HEADER.pack(1, ts, nseq) + _jpeg((60 + nseq * 5, 90, 110), (w, h)))
                    meta: dict[str, Any] = {"seq": nseq, "width": w, "height": h, "display": 1, "scale": 2, "captured": ts}
                    if reg:
                        meta["crop_region"] = [float(v) for v in reg]
                    await s.receive(
                        json.dumps({"type": "media.frame.meta", "id": f"m_{nseq}", "session": s.id, "ts": ts, "data": meta})
                    )
                elif mtype == "computer.commands":
                    for item in msg["data"]["cmds"]:
                        dispatched_seqs.append(item.get("frame_seq"))
                        now = s.clock.now() + 0.02
                        # Simulate card #1 raising and producing a brand-new post-click frame!
                        nseq = s.ring.seq + 1
                        s.ring.push(
                            Frame(
                                seq=nseq,
                                t=now,
                                jpeg=_jpeg((100 + nseq * 10, 120, 80), (1376, 896)),
                                width=1376,
                                height=896,
                                meta={"display": 1, "scale": 2, "meta_received": True, "captured": now},
                            )
                        )
                        await s.receive(
                            json.dumps(
                                {
                                    "type": "computer.command.results",
                                    "data": {"results": [{"cmd_id": item["cmd_id"], "ok": True, "via": "cg", "at": now}]},
                                }
                            )
                        )

        ws1 = _GameWS()
        s1 = Session(Config(stt="none", provider="fake:scripted"), ws1)
        holder1[0] = s1
        s1.owner = True
        s1.owner_proof = "verified"
        s1.mode = "drive"
        s1.modes.add("drive")
        s1.capture_mode = "screen"
        s1.capabilities.update({"frame.inspect", "frame.inspect.region"})
        s1.displays = {1: {"id": 1, "width_pt": 1440, "height_pt": 900, "scale": 2, "origin": [0, 0]}}

        class _ScriptedRT(QwenRealtimeAdapter):
            def __init__(self, replies: list[str]) -> None:
                super().__init__(api_key="test")
                self._ws = object()
                self._replies = list(replies)
                self.texts: list[str] = []

            async def stream_turn(self, context, frame, user_text="", **kwargs):  # type: ignore[override]
                self.texts.append(user_text)
                self._ws_turn_items.append(_WsTurn(item_ids=[f"it_{len(self._ws_turn_items)}"]))
                reply = self._replies.pop(0) if self._replies else "done ok\n"
                for ln in reply.splitlines(keepends=True):
                    yield ln

        ad1 = _ScriptedRT(
            [
                "combo\nclick 220 860\nclick 640 860\nclick 500 700\nend\n",  # step 0 cruise -> union span > 35% -> full-screen inspect!
                "combo\nclick 220 860\nclick 640 860\nclick 500 700\nend\n",  # step 1 fullscreen -> 3 clicks with fresh frame_seq!
                "done 已完成多点操作\n",
            ]
        )
        ag1 = QwenDirectLiveAgent(s1, adapter=ad1, db_path=":memory:", enable_roi_guard=False, heartbeat_s=0.05)
        s1.live = ag1
        await ag1.start()
        s1.media(HEADER.pack(1, 0.1, 1) + _jpeg((30, 30, 30), (1024, 640)))
        await s1.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s1.id,
                    "ts": 0.1,
                    "data": {"seq": 1, "width": 1024, "height": 640, "display": 1, "scale": 2, "captured": 0.1},
                }
            )
        )
        try:
            await ag1._run_utterance(None, "依次点击三个选项并提交", text_input=True)
            assert len(frame_reqs1) >= 1
            assert frame_reqs1[0].get("region") is None, f"wide-span combo (>35%) must use full-screen: {frame_reqs1}"
            # Verify click #2 and click #3 received refreshed post-click frame_seq (strictly increasing)!
            assert len(dispatched_seqs) == 3
            assert dispatched_seqs[0] is not None and dispatched_seqs[1] is not None and dispatched_seqs[2] is not None
            assert dispatched_seqs[1] > dispatched_seqs[0]
            assert dispatched_seqs[2] > dispatched_seqs[1]
        finally:
            await ag1.close()

        # 1b. Compact multi-point `combo` (span <= 35%) uses a generous padded union box covering ALL points
        # (never narrow-cropping to a single point).
        holder1b: list[Session | None] = [None]
        frame_reqs1b: list[dict[str, Any]] = []

        class _CompactWS:
            async def send(self, raw: str) -> None:
                msg = json.loads(raw)
                s = holder1b[0]
                if s is None:
                    return
                if msg.get("type") == "frame.request":
                    req = dict(msg.get("data") or {})
                    frame_reqs1b.append(req)
                    reg = req.get("region")
                    nseq = max(s.ring.seq, s.roi_ring.seq) + 1
                    ts = s.clock.now() + 0.01
                    w, h = (992, 640) if reg else (1376, 896)
                    s.media(HEADER.pack(1, ts, nseq) + _jpeg((70, 90, 110), (w, h)))
                    meta: dict[str, Any] = {"seq": nseq, "width": w, "height": h, "display": 1, "scale": 2, "captured": ts}
                    if reg:
                        meta["crop_region"] = [float(v) for v in reg]
                    await s.receive(
                        json.dumps({"type": "media.frame.meta", "id": f"m_{nseq}", "session": s.id, "ts": ts, "data": meta})
                    )

        ws1b = _CompactWS()
        s1b = Session(Config(stt="none", provider="fake:scripted"), ws1b)
        holder1b[0] = s1b
        s1b.owner = True
        s1b.owner_proof = "verified"
        s1b.mode = "drive"
        s1b.modes.add("drive")
        s1b.capture_mode = "screen"
        s1b.capabilities.update({"frame.inspect", "frame.inspect.region"})
        s1b.displays = {1: {"id": 1, "width_pt": 1440, "height_pt": 900, "scale": 2, "origin": [0, 0]}}
        ad1b = _ScriptedRT(["combo\nclick 380 860\nclick 440 860\nend\n", "done 已核对\n"])
        ag1b = QwenDirectLiveAgent(s1b, adapter=ad1b, db_path=":memory:", enable_roi_guard=False, heartbeat_s=0.05)
        s1b.live = ag1b
        await ag1b.start()
        s1b.media(HEADER.pack(1, 0.1, 1) + _jpeg((30, 30, 30), (1024, 640)))
        await s1b.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s1b.id,
                    "ts": 0.1,
                    "data": {"seq": 1, "width": 1024, "height": 640, "display": 1, "scale": 2, "captured": 0.1},
                }
            )
        )
        try:
            await ag1b._run_utterance(None, "依次点击相邻两个选项", text_input=True)
            assert len(frame_reqs1b) >= 1
            reg = frame_reqs1b[0].get("region")
            assert reg is not None
            rx, ry, rw, rh = reg
            assert rw >= 500 and rh >= 420
            assert rx <= 380 and (rx + rw) >= 440 and ry <= 860 and (ry + rh) >= 860
        finally:
            await ag1b.close()

        # 2. Repeated `combo_aborted` (2 in a row) falls back to full-screen + triggers Visual Strategy Advisor
        # and instructs single-step clicking.
        ws2 = _RecordingWS()
        s2 = _make_session(ws2)
        s2.capabilities.add("frame.inspect")
        advisor_calls2: list[str] = []
        ad2 = _ScriptedStubAdapter(
            [
                "combo\nclick 380 860\nclick 440 860\nend\n",
                "combo\nclick 380 860\nclick 440 860\nend\n",
                "click 380 860\n",
                "done 已单步出牌\n",
            ]
        )
        ag2 = QwenDirectLiveAgent(s2, adapter=ad2, db_path=":memory:", enable_roi_guard=False, heartbeat_s=0.05)

        async def _adv2(*, reason, **kwargs):
            advisor_calls2.append(reason)
            return "[策略顾问建议]\n1) 牌面已抬起。\n2) 请单步 click 500 720 出牌。\n3) 勿用整串 combo。"

        ag2._consult_visual_strategy_advisor = _adv2  # type: ignore[method-assign]
        orig_disp2 = ag2._dispatch_dsl
        combo_hits = [0]

        async def _disp2(cmd: ActionCommand, *args, **kwargs):
            if cmd.verb == "combo":
                combo_hits[0] += 1
                ag2._last_batch_hint = "[连招在第 2 步中断: stale_target]"
                return "combo_aborted(1/2:stale_target)", "observe"
            if cmd.verb == "click":
                nxt = _frame(seq=s2.ring.seq + 1, t=s2.clock.now() + 0.05, color=(120, 180, 90))
                s2.ring.push(nxt)
                ag2._last_action_pixel_changed = True
                return "dispatched_check_new_frame", "continue"
            return await orig_disp2(cmd, *args, **kwargs)

        ag2._dispatch_dsl = _disp2  # type: ignore[method-assign]
        await ag2.start()
        try:
            await ag2._run_utterance(None, "斗地主连选两张牌出牌", text_input=True)
            assert combo_hits[0] == 2
            assert "combo_aborted_repeat" in advisor_calls2
            assert any("连招连续中断" in c and "单步 click" in c for c in ad2.calls)
        finally:
            await ag2.close()

        # 3. Consecutive static `wait` >= 2 drops `sticky_roi` to full-screen, injects anti-wait hint,
        # and triggers Visual Strategy Advisor on strategy/game tasks (never trapped in wait x5 with cmds=0!).
        holder3: list[Session | None] = [None]
        frame_reqs3: list[dict[str, Any]] = []

        class _StaticWaitWS:
            async def send(self, raw: str) -> None:
                msg = json.loads(raw)
                s = holder3[0]
                if s is None:
                    return
                if msg.get("type") == "frame.request":
                    req = dict(msg.get("data") or {})
                    frame_reqs3.append(req)
                    reg = req.get("region")
                    nseq = max(s.ring.seq, s.roi_ring.seq) + 1
                    ts = s.clock.now() + 0.01
                    w, h = (992, 640) if reg else (1376, 896)
                    # Static identical color frame
                    s.media(HEADER.pack(1, ts, nseq) + _jpeg((45, 55, 65), (w, h)))
                    meta: dict[str, Any] = {"seq": nseq, "width": w, "height": h, "display": 1, "scale": 2, "captured": ts}
                    if reg:
                        meta["crop_region"] = [float(v) for v in reg]
                    await s.receive(
                        json.dumps({"type": "media.frame.meta", "id": f"m_{nseq}", "session": s.id, "ts": ts, "data": meta})
                    )

        ws3 = _StaticWaitWS()
        s3 = Session(Config(stt="none", provider="fake:scripted"), ws3)
        holder3[0] = s3
        s3.owner = True
        s3.owner_proof = "verified"
        s3.mode = "drive"
        s3.modes.add("drive")
        s3.capture_mode = "screen"
        s3.capabilities.update({"frame.inspect", "frame.inspect.region"})
        s3.displays = {1: {"id": 1, "width_pt": 1440, "height_pt": 900, "scale": 2, "origin": [0, 0]}}
        advisor_calls3: list[str] = []
        ad3 = _ScriptedRT(
            [
                "inspect 100 100 400 300\n",  # step 0 -> enters ROI crop
                "wait 100\n",  # step 1 -> static wait #1
                "wait 100\n",  # step 2 -> static wait #2 -> MUST drop sticky_roi -> fullscreen + anti-wait + advisor!
                "done 已看到开始按钮\n",
            ]
        )
        ag3 = QwenDirectLiveAgent(s3, adapter=ad3, db_path=":memory:", enable_roi_guard=False, heartbeat_s=0.05)
        s3.live = ag3

        async def _adv3(*, reason, **kwargs):
            advisor_calls3.append(reason)
            return "[策略顾问建议]\n1) 游戏等待开始。\n2) 请点击开始按钮 click 500 650。\n3) 不要继续 wait。"

        ag3._consult_visual_strategy_advisor = _adv3  # type: ignore[method-assign]
        await ag3.start()
        s3.media(HEADER.pack(1, 0.1, 1) + _jpeg((45, 55, 65), (1024, 640)))
        await s3.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s3.id,
                    "ts": 0.1,
                    "data": {"seq": 1, "width": 1024, "height": 640, "display": 1, "scale": 2, "captured": 0.1},
                }
            )
        )
        try:
            await ag3._run_utterance(None, "点击继续按钮", text_input=True)
            assert any(req.get("region") is None for req in frame_reqs3), f"expected fullscreen escape: {frame_reqs3}"
            assert any("[视野恢复]" in t and "避免继续空等" in t for t in ad3.texts), f"expected generic recovery hint: {ad3.texts}"
            assert "wait_loop_rescue" in advisor_calls3, f"expected advisor rescue: {advisor_calls3}"
        finally:
            await ag3.close()

    asyncio.run(run())
