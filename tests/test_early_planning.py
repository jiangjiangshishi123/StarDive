"""The verifier and the speculative planner can finish in either order."""

import asyncio
from dataclasses import replace

import pytest

from test_brain import _screen_moves_after_each_action, clicks, make


def _pair():
    brain, provider, backend, judge = make(
        ["click 10 10\n", 'click 20 20\ndone "second"\n'], max_turns=2, verify_done=False
    )
    _screen_moves_after_each_action(brain)
    return brain, provider, backend, judge


@pytest.mark.parametrize("order", ["immediate", "reader_queued", "streaming"])
@pytest.mark.parametrize("score", [0.79, 0.8, 0.99, None, TimeoutError(), ValueError()])
def test_only_an_already_verified_turn_skips_the_next_request(monkeypatch, order, score):
    brain, provider, backend, judge = _pair()
    ready = asyncio.Event()
    started = []
    before_verdict = []
    original = provider.stream

    async def stream(*args, **kwargs):
        started.append(len(started) + 1)
        if len(started) == 2 and order == "streaming":
            ready.set()
        async for token in original(*args, **kwargs):
            yield token

    async def hints(frame):
        if len(started) == 1 and order == "reader_queued":
            # The verifier resumes after _turn queues the reader but before its first token.
            ready.set()
        return []

    decide = judge.decide

    async def verdict(questions, **kwargs):
        if questions[0].name == "step_done":
            if order != "immediate":
                await ready.wait()
            before_verdict.append(len(clicks(backend)))
            if isinstance(score, Exception):
                raise score
            if score is None:
                return []
            judge.answers["step_done"] = score
        return await decide(questions, **kwargs)

    monkeypatch.setattr(provider, "stream", stream)
    monkeypatch.setattr(brain, "_frame_hints", hints)
    monkeypatch.setattr(judge, "decide", verdict)

    async def run():
        async with asyncio.timeout(3):  # a serialized planner would deadlock
            return await brain.run("advance")

    result = asyncio.run(run())
    verified = isinstance(score, float) and score >= brain.cfg.early_done_threshold
    assert result.status == "done"
    assert result.turns == len(clicks(backend)) == (1 if verified else 2)
    assert before_verdict == [1]
    assert started == ([1] if verified and order != "streaming" else [1, 2])
    if verified:
        assert result.verified_p == score
    else:
        assert result.summary == "second" and len(clicks(backend)) == 2


@pytest.mark.parametrize(
    "change", ["heartbeat", "clock", "target", "window", "display", "full", "replaced", "discarded", "held", "stop"]
)
def test_early_verdict_must_still_describe_the_shared_target(monkeypatch, change):
    brain, provider, backend, judge = _pair()
    decide = judge.decide

    async def verdict(questions, **kwargs):
        answers = await decide(questions, **kwargs)
        if questions[0].name != "step_done":
            return answers
        frame = kwargs["images"][0]
        if change == "stop":
            brain.killswitch.trigger("stop")
        elif change == "held":
            brain.frames_held = lambda: ("privacy", brain.clock.now())
        elif change == "discarded":
            frame.meta["discarded"] = True
        elif change == "replaced":
            brain.ring.pop_seq(frame.seq)
            brain.ring.push(replace(frame), seq=frame.seq)
        else:
            current = replace(frame, meta=dict(frame.meta), changed=False)
            if change == "window":
                current.meta["windows"] = [[2]]
            elif change == "display":
                current.display = replace(current.display, display_id=2)
            elif change != "heartbeat":
                current.jpeg = b"different"
                current.changed = True
                current.meta["changed_rect"] = {
                    "clock": [1200, 12, 15, 8],
                    "target": [9, 9, 10, 10],
                    "full": [0, 0, 1280, 831],
                }[change]
            brain.ring.push(current)
        return answers

    monkeypatch.setattr(judge, "decide", verdict)
    result = asyncio.run(brain.run("advance"))
    valid = change in ("heartbeat", "clock")
    assert result.status == ("done" if valid else "stopped" if change == "stop" else "unverified")
    assert result.verified_p == (0.9 if valid else None)
    assert len(provider.calls) == len(clicks(backend)) == 1


@pytest.mark.parametrize("event", ["cancel", "window", "stop"])
def test_held_action_never_runs_after_verification_is_invalidated(monkeypatch, event):
    brain, provider, backend, judge = _pair()
    streamed = asyncio.Event()
    original = provider.stream

    async def stream(*args, **kwargs):
        async for token in original(*args, **kwargs):
            yield token
        if len(provider.calls) == 2:
            streamed.set()

    decide = judge.decide

    async def verdict(questions, **kwargs):
        if questions[0].name == "step_done":
            await streamed.wait()
            if event == "cancel":
                raise asyncio.CancelledError
            if event == "stop":
                brain.killswitch.trigger("stop")
            else:
                frame = kwargs["images"][0]
                brain.ring.push(replace(frame, meta={"windows": [[2]]}))
            judge.answers["step_done"] = 0.1
        return await decide(questions, **kwargs)

    monkeypatch.setattr(provider, "stream", stream)
    monkeypatch.setattr(judge, "decide", verdict)

    async def run():
        async with asyncio.timeout(3):
            return await brain.run("advance")

    if event == "cancel":
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(run())
    else:
        result = asyncio.run(run())
        assert result.status == ("stopped" if event == "stop" else "unverified")
        assert result.verified_p is None
    assert len(provider.calls) == 2 and len(clicks(backend)) == 1
    assert brain._hold is None


@pytest.mark.parametrize("new_target", [False, True])
def test_one_fresh_recheck_can_finish_only_on_the_same_target(monkeypatch, new_target):
    brain, provider, backend, judge = _pair()
    decide = judge.decide
    scored = []

    async def verdict(questions, **kwargs):
        if questions[0].name == "step_done":
            frame = kwargs["images"][0]
            scored.append(frame.seq)
            if len(scored) == 1:
                meta = {"windows": [[2]]} if new_target else {}
                brain.ring.push(replace(frame, jpeg=b"settled", meta=meta))
                judge.answers["step_done"] = 0.1
            else:
                judge.answers["step_done"] = 0.9
        return await decide(questions, **kwargs)

    monkeypatch.setattr(judge, "decide", verdict)
    result = asyncio.run(brain.run("advance"))
    assert result.status == ("unverified" if new_target else "done")
    assert result.verified_p == (None if new_target else 0.9)
    assert len(scored) == (1 if new_target else 2)
    assert len(provider.calls) == len(clicks(backend)) == 1


def test_view_loss_while_draining_a_cancelled_stream_invalidates_the_verdict(monkeypatch):
    brain, provider, backend, judge = _pair()
    streaming = asyncio.Event()
    original = provider.stream

    async def stream(*args, **kwargs):
        if provider.calls:
            streaming.set()
            try:
                await asyncio.Event().wait()
            finally:
                brain.ring.newest().meta["discarded"] = True
        async for token in original(*args, **kwargs):
            yield token

    decide = judge.decide

    async def verdict(questions, **kwargs):
        if questions[0].name == "step_done":
            await streaming.wait()
        return await decide(questions, **kwargs)

    monkeypatch.setattr(provider, "stream", stream)
    monkeypatch.setattr(judge, "decide", verdict)

    async def run():
        async with asyncio.timeout(3):
            return await brain.run("advance")

    result = asyncio.run(run())
    assert result.status == "unverified" and result.verified_p is None
    assert len(clicks(backend)) == 1 and brain._hold is None
