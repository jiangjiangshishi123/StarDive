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


@pytest.mark.parametrize(
    "event,status,wait_count",
    [
        ("before_cancel", "done", 1),
        ("during_cancel", "done", 1),
        ("paired_during_cancel", "done", 0),
        ("legacy", "done", 0),
        ("silent", "unverified", 1),
        ("old_capture", "unverified", 1),
        ("scale", "unverified", 1),
        ("region", "unverified", 1),
        ("wrong_display", "unverified", 1),
        ("discarded", "unverified", 1),
        ("discarded_during_cancel", "unverified", 0),
        ("held", "unverified", 1),
        ("hold_and_clear", "unverified", 1),
        ("takeover", "unverified", 1),
        ("takeover_during_cancel", "unverified", 0),
        ("newer", "unverified", 1),
        ("replacement", "unverified", 1),
        ("stop", "stopped", 1),
        ("cancel", "cancelled", 1),
    ],
)
def test_a_passing_score_can_only_wait_for_its_own_matching_tail(event, status, wait_count):
    import json
    from types import SimpleNamespace

    from freefall.config import Config
    from freefall.providers.fake import FakeProvider
    from freefall.server.session import Session
    from test_server import frame

    async def run():
        posted, scored, waits = [], [], []

        async def send(raw):
            msg = json.loads(raw)
            if msg["type"] == "computer.commands":
                for cmd in msg["data"]["cmds"]:
                    posted.append(cmd["line"])
                    session.resolve(cmd["cmd_id"], {"ok": True, "at": 0.2})

        async def meta(seq, **fields):
            if event == "legacy":
                return
            data = {"seq": seq, "display": 1, "scale": 2.0, "captured": 0.3} | fields
            await session.receive(json.dumps({"type": "media.frame.meta", "data": data}))

        cfg = Config(provider="fake", decider="fake", grounder="", stt="none")
        session = Session(cfg, ws=SimpleNamespace(send=send))
        try:
            displays = [{"id": 1}] if event.startswith("discarded") else []
            await session.create({"mode": "drive", "displays": displays})
            session.media(frame(1))
            await meta(1)
            provider = FakeProvider(script=["click 10 10\n", "click 20 20\n"])
            brain = session.brain(model=provider)
            brain.decider.answers.update(risk=0, step_done=0.95)
            settle = brain._settle
            decide = brain.decider.decide
            discard = brain._discard_held_turn
            wait_for = session.ring.wait_for

            async def settled():
                session.media(frame(2, "blue"))
                await meta(2)
                return await settle()

            async def verdict(questions, **kwargs):
                if questions[0].name == "step_done":
                    scored.append(kwargs["images"][0].seq)
                    session.media(frame(3, "blue"))
                    await meta(3)
                    if event not in ("during_cancel", "takeover_during_cancel"):
                        session.media(frame(4, "blue"))
                return await decide(questions, **kwargs)

            async def finish(task):
                await discard(task)
                if event in ("during_cancel", "takeover_during_cancel"):
                    session.media(frame(4, "blue"))
                    if event == "takeover_during_cancel":
                        brain.interrupt()
                elif event == "paired_during_cancel":
                    await meta(4)
                elif event == "discarded_during_cancel":
                    with pytest.raises(ValueError, match="outside shared scope"):
                        await meta(4, display=2)
                session.ring.wait_for = waiting

            async def deliver():
                if event == "discarded":
                    with pytest.raises(ValueError, match="outside shared scope"):
                        await meta(4, display=2)
                    return
                if event == "silent":
                    return
                if event in ("held", "hold_and_clear"):
                    session.note_frames_held("privacy")
                    if event == "hold_and_clear":
                        session.note_frames_held(None)
                if event == "takeover":
                    brain.interrupt()
                if event == "newer":
                    session.media(frame(5, "blue"))
                    await meta(5)
                if event == "replacement":
                    removed = session.ring.pop_seq(4)
                    session.ring.push(replace(removed, meta=dict(removed.meta)), seq=4)
                if event == "stop":
                    brain.killswitch.trigger("stop")
                if event == "cancel":
                    owner.cancel()
                changes = {
                    "wrong_display": {"display": 2},
                    "old_capture": {"captured": 0.1},
                    "scale": {"scale": 1},
                    "region": {"region": [1, 0, 64, 48]},
                }
                await meta(4, **changes.get(event, {}))

            async def waiting(predicate, timeout, *args, **kwargs):
                assert brain._hold is None
                waits.append(timeout)
                delivery = asyncio.create_task(deliver())
                try:
                    return await wait_for(predicate, timeout, *args, **kwargs)
                finally:
                    await delivery

            brain._settle = settled
            brain.decider.decide = verdict
            brain._discard_held_turn = finish
            async with asyncio.timeout(2):
                owner = asyncio.create_task(brain.run("advance"))
                if event == "cancel":
                    with pytest.raises(asyncio.CancelledError):
                        await owner
                else:
                    result = await owner
                    assert result.status == status
                    assert result.verified_p == (0.95 if status == "done" else None)
            assert posted == ["click 10 10"] and scored == [2]
            assert len(provider.calls) == 1 and brain._hold is None
            assert not session.ring._waiters
            assert len(waits) == wait_count
            assert all(0 < timeout <= 0.05 for timeout in waits)
        finally:
            await session.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "event,wait_count",
    [
        ("silent", 1),
        ("late_reply", 1),
        ("drain_expired", 0),
        ("changed_during_cancel", 0),
        ("changed_while_waiting", 1),
        ("prefix_removed", 1),
        ("budget", 1),
        ("two_pending", 0),
        ("missing_source", 0),
        ("changed", 0),
        ("resized", 0),
        ("replaced_during_cancel", 0),
        ("removed_during_cancel", 0),
        ("low", 0),
        ("invalid", 0),
    ],
)
def test_matching_defaults_cannot_stand_in_for_missing_frame_metadata(monkeypatch, event, wait_count):
    brain, provider, backend, judge = _pair()
    decide = judge.decide
    discard = brain._discard_held_turn
    waits = []
    now = 1.0

    async def verdict(questions, **kwargs):
        if questions[0].name == "step_done":
            scored = kwargs["images"][0]
            scored.meta["meta_received"] = event != "missing_source"
            brain.ring.push(replace(scored, meta={"meta_received": event != "two_pending"}))
            last = brain.ring.push(replace(scored, meta={}))
            if event == "changed":
                last.jpeg = b"different"
            if event == "resized":
                last.width -= 1
            if event == "low":
                judge.answers["step_done"] = 0.1
                last.meta["display"] = 2  # a low score keeps the existing rejection
            if event == "invalid":
                judge.answers["step_done"] = 1.1
            monkeypatch.setattr(brain.clock, "now", lambda: now)
            if event == "budget":
                brain._deadline = now + 0.02
        return await decide(questions, **kwargs)

    async def finish(task):
        nonlocal now
        await discard(task)
        now += 0.01
        tail = brain.ring.newest()
        if event == "drain_expired":
            now += 0.05
            tail.meta["meta_received"] = True
        if event == "changed_during_cancel":
            tail.jpeg = b"new"
            tail.meta.update(meta_received=True, changed_rect=[1200, 12, 15, 8])
        if event in ("replaced_during_cancel", "removed_during_cancel"):
            brain.ring.pop_seq(tail.seq)
            if event == "replaced_during_cancel":
                brain.ring.push(replace(tail, meta={"meta_received": True}), seq=tail.seq)
        monkeypatch.setattr(brain.ring, "wait_for", wait)

    async def wait(predicate, timeout):
        nonlocal now
        waits.append(timeout)
        if event in ("late_reply", "changed_while_waiting", "prefix_removed"):
            tail = brain.ring.newest()
            if event == "late_reply":
                now += 0.05
            elif event == "prefix_removed":
                brain.ring.pop_seq(tail.seq - 1)
            else:
                tail.jpeg = b"new"
                tail.meta["changed_rect"] = [1200, 12, 15, 8]
            tail.meta["meta_received"] = True
            return tail
        return None

    monkeypatch.setattr(judge, "decide", verdict)
    monkeypatch.setattr(brain, "_discard_held_turn", finish)
    result = asyncio.run(brain.run("advance"))
    assert result.status == "unverified" and result.verified_p is None
    assert len(provider.calls) == len(clicks(backend)) == 1 and brain._hold is None
    assert len(waits) == wait_count
    if waits:
        assert waits[0] == pytest.approx(0.01 if event == "budget" else 0.04)


class _UpdatingView:
    """Paired, synthetic frames and scripted requests with explicit scheduling barriers."""

    def __init__(self, *scripts, **cfg):
        from freefall.commands import MUTATING
        from freefall.providers.raixis import _STEP_REQUEST_CTX

        self.brain, self.provider, self.backend, self.judge = make(
            list(scripts), **{"max_turns": 2, "verify_done": False, **cfg}
        )
        self.posted, self.scored, self.planned, self.requests = [], [], [], []
        self.finished = [asyncio.Event() for _ in scripts]
        self.brain.ring.newest().meta.update(meta_received=True, display=1, captured=0.1, windows=[[1]])
        execute, stream = self.brain.executor.execute, self.provider.stream

        async def record(cmd, frame):
            result = await execute(cmd, frame)
            if cmd.verb in MUTATING:
                self.posted.append(cmd.verb)
                result.posted_client_t = 0.2
                self.update()
            return result

        async def plan(messages, *, images, **kwargs):
            self.requests.append(_STEP_REQUEST_CTX.get())
            self.planned.append([f.seq for f in images])
            completed = self.finished[len(self.planned) - 1]
            async for chunk in stream(messages, images=images, **kwargs):
                yield chunk
            completed.set()

        self.brain.executor.execute = record
        self.provider.stream = plan

    def update(self, **fields):
        ring = self.brain.ring
        frame = ring.newest()
        meta = dict(frame.meta, captured=0.3, changed_rect=[100, 80, 1000, 700]) | fields
        return ring.push(replace(frame, jpeg=bytes([ring.seq]), t=self.brain.clock.now(), meta=meta))

    def run(self, on_score):
        decide = self.judge.decide

        async def check(questions, **kwargs):
            if questions[0].name == "step_done":
                self.scored.append(kwargs["images"][0].seq)
                score = await on_score(len(self.scored))
                if score is None:
                    return []
                if isinstance(score, bool):
                    from freefall.decide.base import Answer

                    return [Answer("step_done", "predicate", probability=score, backend="fake")]
                self.judge.answers["step_done"] = score
            return await decide(questions, **kwargs)

        async def run():
            async with asyncio.timeout(3):
                self.judge.decide = check
                try:
                    return await self.brain.run("Check the panel")
                finally:
                    assert self.brain._hold is None
                    assert not self.brain.ring._waiters
                    self.brain.tasks.close()

        return asyncio.run(run())


@pytest.mark.parametrize(
    "first",
    [
        'type "sample"',
        "press tab",
        "key tab",
        "scroll 30 20 0 32",
        "drag 10 10 90 75",
        'open "Sample"',
        'click 10 10\ntype "sample"',
    ],
)
@pytest.mark.parametrize("first_score,second_score", [(0.95, 0.9), (0.95, 0.1), (0.2, 0.1)])
def test_non_click_change_requires_fresh_evidence(first, first_score, second_score):
    view = _UpdatingView(first + "\n", 'click 30 40\ndone "next"\n')

    async def score(n):
        if n == 1:
            view.update(changed_rect=[1200, 12, 15, 8])
            return first_score
        return second_score

    result = view.run(score)
    complete = second_score >= 0.8
    count = len(first.splitlines())
    assert view.scored == [count + 1, count + 2]
    assert result.status == "done"
    assert result.turns == (1 if complete else 2)
    assert result.verified_p == (second_score if complete else None)
    assert view.planned == ([[1]] if complete else [[1], [count + 2]])
    assert len(view.posted) == count + (not complete)


@pytest.mark.parametrize(
    "script,status", [('say "Which item?"\n', "asked"), ('answer "Current"\ndone "checked"\n', "done")]
)
@pytest.mark.parametrize("before", [0.2, 0.95])
def test_reply_planned_on_the_rechecked_view_is_delivered(script, status, before):
    view = _UpdatingView("click 10 10\n", script)

    async def score(n):
        if n == 1:
            view.update()
            await view.finished[1].wait()
            return before
        return 0.9

    result = view.run(score)
    assert (result.status, result.turns) == (status, 2)
    assert view.scored == [2, 3] and view.planned == [[1], [3]]
    assert view.posted == ["click"] and view.brain.said == ["Which item?" if status == "asked" else "Current"]
    assert result.verified_p == (0.9 if status == "done" else None)


@pytest.mark.parametrize(
    "new_plan,expected",
    [
        ('answer "New"\ndone "checked"\n', "done"),
        ('say "Which?"\n', "asked"),
        ('click 20 20\ndone "no"\n', "unverified"),
    ],
)
def test_a_new_passing_score_cannot_authorize_an_old_reply_or_an_action(new_plan, expected):
    view = _UpdatingView("click 10 10\n", 'answer "Old"\ndone "stale"\n', new_plan)

    async def score(n):
        if n == 1:
            await view.finished[1].wait()
            view.update()
            return 0.2
        return 0.95

    result = view.run(score)
    assert (result.status, result.turns) == (expected, 1 if expected == "unverified" else 2)
    assert view.scored == [2, 3] and view.planned == [[1], [2], [3]]
    assert view.posted == ["click"]
    assert view.brain.said == {"done": ["New"], "asked": ["Which?"], "unverified": []}[expected]


def test_changed_view_replans_after_drain_with_fresh_identity_and_original_turn_budget():
    view = _UpdatingView("click 10 10\n", "click 20 20\nhold mouse\n", 'press tab\ndone "current"\n', frames_per_turn=2)
    brain = view.brain
    discard = brain._discard_held_turn
    settle = brain._settle
    drained = []

    async def settled():
        if not view.scored:
            brain.feedback.append("check the active panel")
            brain.extra_images.append(replace(brain.ring.newest(), label="stale zoom"))
        return await settle()

    async def finish(task):
        await discard(task)
        assert task.done() and len(view.planned) == 2
        drained.append(brain.ring.newest().seq)

    async def score(n):
        if n == 1:
            await view.finished[1].wait()
            view.update()
        return 0.1

    brain._settle = settled
    brain._discard_held_turn = finish
    result = view.run(score)
    assert (result.status, result.summary, result.turns, result.commands) == ("done", "current", 2, 3)
    assert drained == [3] and view.scored == [2, 3]
    assert view.planned == [[1], [1, 2, 2], [3]]
    assert view.posted == ["click", "press"]
    assert [t.turn for t in result.timings] == [1, 2, 2]
    assert result.progress_actions == ["click 10 10", "press tab"]
    assert len({request for request, attempt in view.requests if attempt == 0}) == 3
    prompt = view.provider.calls[2]["messages"][1].content
    assert "check the active panel" in prompt and "stale zoom" not in prompt
    assert not brain._hold_points and not brain._planned_held


@pytest.mark.parametrize("stage", ["check", "drain", "clock", "stop", "cancel"])
def test_abandoning_an_overlapped_turn_never_counts_it(stage):
    view = _UpdatingView("click 10 10\n", "click 20 20\n", max_seconds=0.25)
    brain = view.brain
    discard = brain._discard_held_turn
    draining = []

    async def finish(task):
        await discard(task)
        draining.append(task.done())
        if stage == "drain":
            await asyncio.Event().wait()
        if stage == "clock":
            brain._deadline = brain.clock.now() - 0.001

    async def score(n):
        await view.finished[1].wait()
        if stage == "check":
            await asyncio.Event().wait()
        if stage == "stop":
            brain.killswitch.trigger("explicit stop")
        if stage == "cancel":
            asyncio.current_task().cancel()
            await asyncio.sleep(0)
        return 0.9

    brain._discard_held_turn = finish
    if stage == "cancel":
        with pytest.raises(asyncio.CancelledError):
            view.run(score)
    else:
        result = view.run(score)
        assert (result.status, result.turns, result.commands) == ("stopped" if stage == "stop" else "timeout", 1, 1)
        if stage == "stop":
            assert result.summary == "explicit stop"
    assert draining == [True] and view.posted == ["click"]


@pytest.mark.parametrize(
    "first,repeat",
    [
        ("press tab", "key tab"),
        ("click 10 10", "click 10 10"),
        ('type "test"', 'write "test"'),
        ("double 10 10", "doubleclick 10 10"),
    ],
)
@pytest.mark.parametrize("order", ["existing", "replacement"])
def test_a_recovered_plan_cannot_replay_posted_input(first, repeat, order):
    scripts = ["click 20 20\n"] if order == "replacement" else []
    view = _UpdatingView(first + "\n", *scripts, f'{repeat}\nclick 40 40\ndone "no"\n')

    async def score(n):
        if n == 1:
            if order == "replacement":
                await view.finished[1].wait()
            view.update()
            if order == "existing":
                await view.finished[1].wait()
        return 0.1

    result = view.run(score)
    assert (result.status, result.turns, result.commands) == ("unverified", 1, 1)
    assert view.scored == [2, 3] and len(view.posted) == 1
    assert view.planned == ([[1], [2], [3]] if order == "replacement" else [[1], [3]])


@pytest.mark.parametrize("first_score", [0.1, 0.95])
@pytest.mark.parametrize("event", ["display", "windows", "mapping", "expired", "discarded", "missing", "gap", "hold"])
def test_broken_target_chain_never_enters_a_recheck_or_a_new_plan(event, first_score):
    view = _UpdatingView("click 10 10\n", "click 20 20\n")
    brain = view.brain

    async def score(n):
        if n == 1:
            source = brain.ring.newest()
            bad = view.update(
                **{
                    "display": {"display": 2},
                    "windows": {"windows": [[2]]},
                    "mapping": {"region": [0, 0, 10, 10]},
                    "expired": {"captured": 0.1},
                    "discarded": {"discarded": True},
                    "missing": {"meta_received": False},
                }.get(event, {})
            )
            if event == "gap":
                brain.ring.pop_seq(bad.seq)
            if event == "hold":
                brain.frame_ready = lambda frame: frame is not bad
            brain.ring.push(replace(source, jpeg=b"back", meta=dict(source.meta)))
        return first_score

    result = view.run(score)
    assert result.status == "unverified" and result.turns == 1
    assert view.posted == ["click"] and view.scored == [2] and view.planned == [[1]]


@pytest.mark.parametrize("which", ["recheck", "replan"])
def test_the_extra_request_is_shared_across_the_whole_task(which):
    scripts = ["press tab\n"] if which == "replan" else []
    view = _UpdatingView("press tab\n", *scripts, "click 30 30\n", "click 40 40\n", max_turns=3)

    async def score(n):
        if n == 1:
            if which == "replan":
                await view.finished[1].wait()
            view.update()
            return 0.1 if which == "replan" else 0.95
        if n == 2:
            return 0.1
        view.update()
        return 0.95

    result = view.run(score)
    assert (result.status, result.turns, result.commands) == ("unverified", 2, 2)
    assert view.scored == [2, 3, 4] and view.posted == ["press", "click"]
    assert view.planned == ([[1], [2], [3]] if which == "replan" else [[1], [3]])


@pytest.mark.parametrize("stage", ["drain", "request", "stream"])
@pytest.mark.parametrize("loss", ["stop", "hold", "window", "moved", "timeout", "takeover"])
def test_replacement_requires_continuous_evidence_until_release(stage, loss):
    view = _UpdatingView("click 10 10\n", "click 20 20\n", 'press tab\ndone "new"\n')
    brain = view.brain
    discard, hints, stream = brain._discard_held_turn, brain._frame_hints, view.provider.stream
    lost = []

    def invalidate():
        lost.append(loss)
        if loss == "stop":
            brain.killswitch.trigger("stop")
        if loss == "hold":
            brain.frames_held = lambda: ("privacy", brain.clock.now())
        if loss == "window":
            view.update(windows=[[2]])
        if loss == "moved":
            view.update()
        if loss == "timeout":
            brain._deadline = brain.clock.now() - 0.001
        if loss == "takeover":
            brain.interrupt()

    async def finish(task):
        await discard(task)
        if stage == "drain" and not lost:
            invalidate()

    async def marks(frame):
        if stage == "request" and frame.seq == 3:
            invalidate()
        return await hints(frame)

    async def plan(*args, **kwargs):
        async for token in stream(*args, **kwargs):
            yield token
        if stage == "stream" and len(view.planned) == 3:
            invalidate()

    async def score(n):
        if n == 1:
            await view.finished[1].wait()
            view.update()
        return 0.1

    brain._discard_held_turn = finish
    brain._frame_hints = marks
    view.provider.stream = plan
    result = view.run(score)
    assert lost == [loss]
    assert result.status == {"stop": "stopped", "timeout": "timeout"}.get(loss, "unverified")
    assert result.turns == result.commands == 1
    assert view.scored == [2, 3] and view.posted == ["click"]
    assert view.planned == ([[1], [2], [3]] if stage == "stream" else [[1], [2]])


@pytest.mark.parametrize("explicit", [0.1, 0.5, 0.9, None])
def test_updated_answer_below_early_threshold_still_needs_its_own_explicit_check(explicit):
    view = _UpdatingView(
        "click 10 10\n", 'answer "Current"\ndone "checked"\n', "click 40 40\n", max_turns=3, verify_done=True
    )
    checks = []
    verify = view.brain._verify_done

    async def verify_summary(summary, **kwargs):
        checks.append(summary)
        return await verify(summary, **kwargs)

    async def score(n):
        if n == 1:
            view.update()
            await view.finished[1].wait()
        return 0.1 if n < 3 else explicit

    view.brain._verify_done = verify_summary
    result = view.run(score)
    verified = explicit is not None and explicit >= view.brain.cfg.done_threshold
    assert checks == ["checked"] and view.scored == [2, 3, 3]
    assert result.status == ("done" if verified else "unverified")
    assert view.planned == [[1], [3]] and view.posted == ["click"]
    assert view.brain.said == (["Current"] if verified else [])


@pytest.mark.parametrize("invalid", [None, 1.2, -0.2, float("nan"), True])
def test_no_inheritance_of_a_passing_score_after_an_inconclusive_update(invalid):
    view = _UpdatingView("press tab\n", "click 20 20\n")

    async def score(n):
        if n == 1:
            view.update()
            return 0.95
        return invalid

    result = view.run(score)
    assert (result.status, result.verified_p, result.turns) == ("unverified", None, 1)
    assert view.scored == [2, 3] and view.planned == [[1]] and view.posted == ["press"]


@pytest.mark.parametrize("event", ["second_update", "contradiction", "stale", "nested", "wrong_target"])
def test_recovery_never_retries_an_already_rechecked_update(event):
    view = _UpdatingView("press tab\n", "click 20 20\n", "click 30 30\n")

    async def score(n):
        if n == 1:
            if event == "nested":
                await view.finished[1].wait()
            view.update(**({"changed_rect": []} if event == "contradiction" else {}))
            return 0.95
        if event == "second_update":
            view.update()
        if event == "stale":
            view.brain.ring.newest().meta["captured"] = 0.1
        if event == "wrong_target":
            view.update(display=2)
        return 0.1 if event == "nested" else 0.9

    result = view.run(score)
    assert (result.status, result.turns, result.commands) == ("unverified", 1, 1)
    assert view.posted == ["press"]
    assert view.scored == ([2] if event == "contradiction" else [2, 3])
    assert view.planned == ([[1], [2]] if event == "nested" else [[1]])


def test_a_superseded_unsent_request_never_opens_its_stream():
    view = _UpdatingView("click 10 10\n", 'press tab\ndone "current"\n', 'say "unexpected"\n')
    preparing, changed, crossed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    turn, plan = view.brain._turn, view.provider.stream

    async def hints(frame):
        if frame.seq == 2:
            preparing.set()
            await changed.wait()
        return []

    async def planning(number):
        try:
            return await turn(number)
        finally:
            if number == 2:
                crossed.set()

    async def stream(messages, *, images, **kwargs):
        if images[-1].seq == 2:
            crossed.set()
        async for chunk in plan(messages, images=images, **kwargs):
            yield chunk

    async def score(n):
        if n == 1:
            await preparing.wait()
            view.update()
            changed.set()
            await crossed.wait()
        return 0.1

    view.brain._frame_hints = hints
    view.brain._turn = planning
    view.provider.stream = stream
    result = view.run(score)
    assert (result.status, result.turns) == ("done", 2)
    assert view.planned == [[1], [3]] and view.scored == [2, 3]
    assert view.posted == ["click", "press"]


@pytest.mark.parametrize("script", ['press tab\ndone "current"\n', 'answer "Current"\ndone "checked"\n'])
def test_target_loss_between_release_and_dispatch_cannot_use_a_held_plan(script):
    view = _UpdatingView("click 10 10\n", script)

    async def score(n):
        if n == 1:
            view.update()
            await view.finished[1].wait()
            release = view.brain._hold.set

            def change_before_dispatch():
                asyncio.get_running_loop().call_soon(lambda: view.update(display=2))
                release()

            view.brain._hold.set = change_before_dispatch
            return 0.1
        return 0.95 if script.startswith("answer") else 0.1

    result = view.run(score)
    assert (result.status, result.turns, result.commands) == ("unverified", 1, 1)
    assert view.posted == ["click"] and not view.brain.said


@pytest.mark.parametrize("event", ["error", "cancel", "truncated", "duplicate", "no_text", "nested"])
def test_unsafe_replacement_cannot_fall_through_to_another_request(event):
    from freefall.providers.base import ProviderError

    reply = {
        "duplicate": "press tab\npress tab\n",
        "nested": 'point "item"\n',
        "no_text": "",
    }.get(event, "click 30 30\n")
    view = _UpdatingView("click 10 10\n", "click 20 20\n", reply, "click 40 40\n", max_turns=3)
    stream = view.provider.stream

    async def plan(*args, **kwargs):
        async for chunk in stream(*args, **kwargs):
            if len(view.planned) == 3:
                if event == "error":
                    raise ProviderError("busy", status=503)
                if event == "cancel":
                    owner.cancel()
                    await asyncio.Event().wait()
            yield chunk
        if len(view.planned) == 3 and event == "truncated":
            view.provider.timing.truncated = True

    owner = None

    async def score(n):
        nonlocal owner
        owner = asyncio.current_task()
        if n == 1:
            await view.finished[1].wait()
            view.update()
        return 0.1

    view.provider.stream = plan
    if event == "cancel":
        with pytest.raises(asyncio.CancelledError):
            view.run(score)
    else:
        result = view.run(score)
        assert (result.status, result.turns, result.commands) == ("unverified", 1, 1)
    assert view.posted == ["click"] and view.planned == [[1], [2], [3]]
    assert view.scored == [2, 3]


@pytest.mark.parametrize("repeat", ["move 30 40", "press tab", 'type "sample"'])
def test_replacement_cannot_resend_an_earlier_line_even_after_a_different_action(repeat):
    view = _UpdatingView(
        'move 30 40\npress tab\ntype "sample"\nclick 10 10\n',
        "click 20 20\n",
        f'click 30 30\n{repeat}\ndone "no"\n',
    )

    async def score(n):
        if n == 1:
            await view.finished[1].wait()
            view.update()
        return 0.1

    result = view.run(score)
    assert result.status == "unverified" and result.turns == 1
    assert view.posted == ["press", "type", "click"]
    assert view.scored == [4, 5] and view.planned == [[1], [4], [5]]


@pytest.mark.parametrize("first_score", [0.1, 0.95])
def test_permission_change_during_verification_never_authorizes_a_new_request(first_score):
    from freefall.modes import ExecutionMode

    view = _UpdatingView("press tab\n", "click 20 20\n")

    async def score(n):
        view.update()
        view.brain.cfg.mode = ExecutionMode.BACKGROUND
        return first_score

    result = view.run(score)
    assert result.status == "unverified" and result.turns == 1
    assert view.posted == ["press"] and view.scored == [2] and view.planned == [[1]]
