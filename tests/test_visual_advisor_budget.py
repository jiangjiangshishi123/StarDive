"""The shared Live brain bounds consultation attempts, time and any following input."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

import brain_host
from freefall.config import Config
from freefall.live import qwen_direct as live
from freefall.providers.base import ProviderError
from freefall.types import Frame
from test_configurable_token_limit import _distinct_jpeg, _make_session, _SteppingWS, _TokenStepAdapter


@pytest.fixture(params=["macos", "windows"])
def play(request, monkeypatch):
    host = request.param
    brain_host.as_brain_host(monkeypatch, host)

    async def turn(
        providers,
        *,
        ordinary=False,
        count=1,
        step_seconds=0,
        change=True,
        limit=0,
        checkpoint=0,
        inspect_seconds=None,
        unavailable_steps=0,
        model_seconds=0,
        wire=False,
        command=None,
        gate_seconds=0,
        ack_seconds=0,
        release_veto=None,
        mode="drive",
        next_goal=False,
    ):
        elapsed = 0.0
        clock = SimpleNamespace(monotonic=lambda: 10000 + elapsed, time=time.time, perf_counter=time.perf_counter)
        monkeypatch.setattr(live, "time", clock)
        starts, resolved, streams, closed, hints, dispatches, timeouts = [], [], [], [], [], [], []
        ws = _SteppingWS(_distinct_jpeg)
        s = _make_session(ws, Config(stt="off", provider="fake:scripted"))
        s.platform = host
        s.mode = mode
        s.modes.add(mode)
        s.state = {"frontmost_app": "Fixture", "ax_focus": {"context": "View"}}
        if inspect_seconds is None:
            s.capabilities.clear()

        class Adapter(_TokenStepAdapter):
            async def stream_turn(self, **kwargs):
                nonlocal elapsed
                starts.append(elapsed)
                hints.append("[策略顾问建议]" in (kwargs.get("user_text") or ""))
                elapsed += model_seconds
                async for delta in super().stream_turn(**kwargs):
                    yield delta

        lines = ["inspect\n"] if inspect_seconds is not None else []
        lines += [command or f"click {100 + (i * 181) % 780} {95 + (i * 317) % 790}\n" for i in range(count)]
        adapter = Adapter([*lines, "done 已完成当前任务\n"])
        agent = s.live = live.QwenDirectLiveAgent(
            s,
            adapter=adapter,
            enable_roi_guard=False,
            db_path=":memory:",
            milestone_interval=0,
            max_turn_seconds=limit,
            checkpoint_seconds=checkpoint,
        )

        class Advisor:
            supports_images = True

            def __init__(self, result, cost):
                self.result, self.cost = result, cost

            async def stream(self, messages, *, images, max_tokens, reasoning_effort):
                nonlocal elapsed
                streams.append((self.result, elapsed, len(images), max_tokens, reasoning_effort))
                try:
                    elapsed += self.cost
                    if self.result == "hang":
                        # Trigger the real timeout callback without a wall-clock sleep.
                        loop = asyncio.get_running_loop()
                        now = loop.time
                        loop.time = lambda: now() + self.cost
                        await asyncio.sleep(0)
                        await asyncio.Event().wait()
                    if self.result == "stop":
                        agent._interrupt_for_voice(stop=True)
                        await asyncio.Event().wait()
                    if self.result == "cancelled":
                        raise asyncio.CancelledError
                    if self.result == "fail":
                        raise ProviderError("fixture failure")
                    if self.result == "timeout":
                        raise TimeoutError
                    if self.result == "scope":
                        s.display = 2
                        raise ProviderError("scope changed")
                    if self.result == "discard":
                        images[0].meta["discarded"] = True
                        raise ProviderError("frame retired")
                    yield "核对下一目标" if self.result == "ok" else "   "
                finally:
                    closed.append(self.result)

        def resolve():
            resolved.append(elapsed)
            if len(starts) < unavailable_steps:
                return [SimpleNamespace(supports_images=False), SimpleNamespace(supports_images=True)]
            return [Advisor(*p) for p in providers]

        class TraceAsyncio:
            def __getattr__(self, attr):
                return getattr(asyncio, attr)

            def timeout(self, delay):
                timeouts.append(delay)
                return asyncio.timeout(delay)

        consult = agent._consult_visual_strategy_advisor

        async def measured(**kw):
            with monkeypatch.context() as patch:
                patch.setattr(live, "asyncio", TraceAsyncio())
                return await consult(**kw)

        async def inspect(frame, **kwargs):
            nonlocal elapsed
            elapsed += inspect_seconds or 0
            return frame

        dispatch = agent._dispatch_dsl

        async def record(cmd, *args, **kwargs):
            nonlocal elapsed
            if cmd.verb == "inspect":
                return await dispatch(cmd, *args, **kwargs)
            if cmd.verb in ("done", "answer"):
                return "done", "done"
            dispatches.append(elapsed)
            if wire:
                return await dispatch(cmd, *args, **kwargs)
            i = len(dispatches)
            elapsed += step_seconds
            updated = change if not ordinary else i % 3 == 0
            agent._last_action_pixel_changed = agent._last_action_strong_visual_evidence = updated
            jpeg = _distinct_jpeg(i) if updated else s.ring.newest().jpeg
            s.ring.push(
                Frame(
                    seq=s.ring.seq + 1,
                    t=s.clock.now() + 0.01,
                    jpeg=jpeg,
                    width=640,
                    height=400,
                    meta={"display": 1, "scale": 1, "meta_received": True},
                )
            )
            return ("dispatched_check_new_frame", "continue") if updated else ("dispatched_no_visual_change", "observe")

        live_act = s.live_act
        releases = []

        async def act(lines, *, step):
            nonlocal elapsed
            elapsed += gate_seconds
            if lines == ["release shift"]:
                releases.append(step.source.seq)
                if release_veto == "late_target" and len(releases) == 2:
                    s.state["frontmost_app"] = "Another"
            if release_veto and lines == ["release shift"] and len(releases) == 1:
                # Inject a fresh frame and the gate's decision directly so
                # these negative controls do not depend on callback ordering.
                source = step.source
                s.ring.push(replace(source, seq=s.ring.seq + 1, jpeg=_distinct_jpeg(10), meta=source.meta.copy()))
                step.error = "stale_target"
                if release_veto == "target":
                    s.state["frontmost_app"] = "Another"
                elif release_veto == "focus":
                    s.state["ax_focus"] = {"context": "Other"}
                elif release_veto == "epoch":
                    agent._interrupt_seq += 1
                elif release_veto == "scope":
                    s.display = 2
                elif release_veto == "geometry":
                    s.ring.newest().meta["scale"] = 3
                elif release_veto == "permission":
                    step.error = "permission"
                elif release_veto in ("sent", "no_ack"):
                    step.sent = True
                    if release_veto == "no_ack":
                        step.error = "no_ack"
                return []
            result = await live_act(lines, step=step)
            elapsed += ack_seconds
            return result

        agent._consult_visual_strategy_advisor = measured
        agent._resolve_visual_advisors = resolve
        agent._request_inspect_frame = inspect
        agent._dispatch_dsl = record
        s.live_act = act
        try:
            try:
                await agent.run_text_once(
                    "按顺序逐项点击不同的列表按钮切换页面" if ordinary else "依次点击数独棋盘中的指定格子"
                )
            except asyncio.CancelledError:
                if "stop" not in closed:
                    raise
            first_turn_calls = len(starts)
            if next_goal:
                await agent.run_text_once("按顺序逐项点击不同的列表按钮切换页面")
            assert closed == [row[0] for row in streams]
            assert all(row[2:] == (1, 1200, "low") for row in streams)
            assert wire or not ws.commands
            return SimpleNamespace(
                calls=starts,
                first_turn_calls=first_turn_calls,
                hints=hints,
                dispatches=dispatches,
                streams=[row[:2] for row in streams],
                resolved=resolved,
                successes=agent.stats["strategy_advisor_calls"],
                paused=agent._checkpoint_paused,
                resume=agent._pending_silent_resume,
                commands=ws.commands,
                sent=agent.stats["commands_dispatched"],
                held=list(agent._held_keys),
                releases=releases,
                timeouts=timeouts,
            )
        finally:
            await agent.close()

    return lambda *args, **kwargs: asyncio.run(turn(*args, **kwargs))


@pytest.mark.parametrize("ordinary,steps,maximum", [(True, 24, 4), (False, 15, 10)])
@pytest.mark.parametrize("first,second", [("ok", "fail"), ("fail", "ok"), ("fail", "fail"), ("empty", "empty")])
def test_one_attempt_per_round_regardless_of_outcome(play, ordinary, steps, maximum, first, second):
    r = play([(first, 0), (second, 0)], ordinary=ordinary, count=steps, step_seconds=8)
    assert len(r.streams) == maximum * (1 if first == "ok" else 2)
    assert len(r.resolved) == maximum
    assert r.successes == sum(r.hints) == (maximum if "ok" in (first, second) else 0)
    assert len(r.dispatches) == steps
    assert not r.paused


def test_cancelled_provider_does_not_refund_an_attempt(play):
    r = play([("cancelled", 0)], count=13, step_seconds=8)
    assert len(r.streams) == len(r.resolved) == 10
    assert r.successes == 0


def test_no_usable_provider_neither_spends_an_attempt_nor_starts_cooldown(play):
    r = play([("ok", 0)], count=13, step_seconds=3, unavailable_steps=3)
    assert r.resolved == list(range(0, 39, 3))
    assert len(r.streams) == r.successes == 10
    assert r.streams[0] == ("ok", 9)


@pytest.mark.parametrize("result", ["fail", "empty", "ok"])
def test_same_pixels_in_new_frames_use_long_cooldown_even_after_failure(play, result):
    r = play([(result, 0)], change=False, count=3, step_seconds=3)
    assert r.streams == [(result, 0), (result, 9)]


def test_changed_frame_cooldown_starts_at_round_end(play):
    r = play([("fail", 2), ("empty", 2)], count=3, step_seconds=2)
    assert r.streams == [("fail", 0), ("empty", 2), ("fail", 8), ("empty", 10)]


@pytest.mark.parametrize("limit,checkpoint", [(10, 0), (0, 10), (10, 1)])
def test_inspection_leaves_one_second_for_both_providers(play, limit, checkpoint):
    r = play([("timeout", 0.25), ("ok", 0.5)], inspect_seconds=9, limit=limit, checkpoint=checkpoint)
    assert r.streams == [("timeout", 9), ("ok", 9.25)]
    assert r.timeouts == [1, 0.75]
    assert r.successes == 1 and r.hints[1]
    assert r.dispatches == [9.75]


@pytest.mark.parametrize("cost", [10, 10.01])
def test_expired_after_inspect_never_starts_consultation_or_next_model(play, cost):
    r = play([("ok", 0)], inspect_seconds=cost, limit=10)
    assert r.calls == [0] and not r.resolved and not r.dispatches
    assert r.paused and not r.resume


@pytest.mark.parametrize("limit,checkpoint", [(1, 0), (0, 1), (1, 5)])
@pytest.mark.parametrize("result,cost", [("fail", 1), ("ok", 1), ("empty", 1.25)])
def test_late_primary_never_starts_another_request_or_input(play, limit, checkpoint, result, cost):
    r = play([(result, cost), ("ok", 0)], limit=limit, checkpoint=checkpoint)
    assert r.streams == [(result, 0)]
    assert r.timeouts == [1]
    assert not r.successes and not r.calls and not r.dispatches
    assert r.paused and not r.resume


def test_real_timeout_cancels_and_reaps_the_only_active_request(play):
    r = play([("hang", 10.01), ("ok", 0)], inspect_seconds=9, limit=10)
    assert r.streams == [("hang", 9)]
    assert r.timeouts == [1]
    assert r.calls == [0] and not r.dispatches and r.paused


def test_primary_timeout_reaps_the_stream_and_reserves_the_remaining_round(play):
    # The provider advances the loop past its subdeadline, without a real sleep.
    r = play([("hang", 6.25), ("ok", 0.5)])
    assert r.streams == [("hang", 0), ("ok", 6.25)]
    assert r.timeouts == [6, 3.75]
    assert r.successes == 1 and r.hints[0]
    assert r.dispatches == [6.75]


@pytest.mark.parametrize("result", ["fail", "empty", "timeout"])
def test_early_failure_returns_unused_primary_time_to_fallback(play, result):
    r = play([(result, 0.25), ("ok", 0.5)])
    assert r.timeouts == [6, 9.75]
    assert r.streams == [(result, 0), ("ok", 0.25)]
    assert r.successes == 1 and r.hints[0]


def test_single_provider_keeps_the_full_round(play):
    r = play([("ok", 8)])
    assert r.timeouts == [10] and r.streams == [("ok", 0)]
    assert r.successes == 1 and r.hints[0]


def test_late_success_does_not_supplant_the_backup_or_reset_the_round(play):
    r = play([("ok", 6.25), ("ok", 0.5)], limit=8)
    assert r.timeouts == [6, 1.75]
    assert r.streams == [("ok", 0), ("ok", 6.25)]
    assert r.successes == 1 and r.hints[0]


def test_cancelled_primary_never_starts_the_backup(play):
    r = play([("cancelled", 0), ("ok", 0)])
    assert r.streams == [("cancelled", 0)]
    assert not r.successes and not any(r.hints)


def test_primary_exhausting_the_round_leaves_only_the_main_model(play):
    r = play([("timeout", 10), ("ok", 0)], limit=12)
    assert r.timeouts == [6] and r.streams == [("timeout", 0)]
    assert r.dispatches == [10] and not r.paused


def test_without_turn_limit_the_round_still_ends_at_ten_seconds(play):
    r = play([("fail", 8), ("ok", 2)])
    assert r.timeouts == [6, 2]
    assert r.successes == 0 and not any(r.hints)
    assert r.dispatches == [10] and not r.paused


@pytest.mark.parametrize("primary", [True, False])
def test_stop_closes_the_active_stream_without_further_requests(play, primary):
    providers = [("stop", 0), ("ok", 0)] if primary else [("fail", 0), ("stop", 0)]
    r = play(providers)
    assert r.streams == providers[: 1 if primary else 2]
    assert not r.calls and not r.dispatches and not r.paused and not r.resume


@pytest.mark.parametrize("reason", ["discard", "scope"])
def test_retired_frame_cannot_be_sent_to_fallback_or_main_model(play, reason):
    r = play([(reason, 0), ("ok", 0)])
    assert r.streams == [(reason, 0)] and not r.calls and not r.dispatches


def test_next_goal_does_not_inherit_advice(play):
    r = play([("ok", 0)], next_goal=True)
    assert r.hints[0] and r.first_turn_calls < len(r.hints)
    assert not any(r.hints[r.first_turn_calls :])


def test_background_uses_the_same_deadline(play):
    r = play([("fail", 0.75), ("ok", 0.25)], mode="background", limit=1)
    assert r.timeouts == [1, 0.25]
    assert r.paused and not r.calls and not r.dispatches


@pytest.mark.parametrize("model_seconds,gate_seconds", [(0.5, 0), (0, 0.5)])
def test_deadline_rechecked_at_model_output_and_client_gate(play, model_seconds, gate_seconds):
    r = play([("ok", 0.5)], limit=1, model_seconds=model_seconds, gate_seconds=gate_seconds, wire=True)
    assert r.calls == [0.5]
    assert not r.commands and r.sent == 0 and r.paused
    if model_seconds:
        assert not r.dispatches


def test_sent_input_stays_counted_when_its_receipt_crosses_deadline(play):
    r = play([("ok", 0.5)], limit=1, ack_seconds=0.5, wire=True)
    assert len(r.commands) == r.sent == 1
    assert r.calls == [0.5] and r.paused


def test_combo_expiry_keeps_first_receipt_and_releases_modifier(play):
    combo = "combo\nhold_key shift\nclick 100 120\nrelease_key shift\nend\n"
    r = play([("ok", 0.5)], limit=1, command=combo, ack_seconds=0.5, wire=True)
    assert r.commands == ["hold shift", "release shift"]
    assert r.paused and r.sent == 1 and not r.held
    assert r.dispatches == [0.5, 0.5]  # The combo and its first member only, before the ACK.


@pytest.mark.parametrize(
    "reason", ["target", "focus", "epoch", "scope", "geometry", "permission", "sent", "no_ack", "late_target"]
)
def test_expired_combo_never_replays_or_retargets_a_release(play, reason):
    combo = "combo\nhold_key shift\nclick 100 120\nrelease_key shift\nend\n"
    r = play([("ok", 0.5)], limit=1, command=combo, ack_seconds=0.5, wire=True, release_veto=reason)
    assert r.commands == ["hold shift"]
    assert len(r.releases) == (2 if reason == "late_target" else 1)
