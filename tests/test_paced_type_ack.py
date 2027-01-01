"""Receipt deadlines at the wire boundary, without a desktop or real-time typing."""

import asyncio
import json

import pytest

from brain_host import as_brain_host
from freefall.commands import Command, parse_line, quote
from freefall.config import Config
from freefall.server.dispatch import LiveStep, WireSink
from freefall.server.session import Session
from freefall.types import Frame


def _wire(monkeypatch, platform="windows", mode="drive"):
    as_brain_host(monkeypatch, platform or "windows")
    session = Session(Config(provider="fake", decider="fake"))
    session.local = False
    session.platform = platform
    session.mode, session.modes = mode, {"drive", "background"}
    session.cmd_id = "c_000000000001"
    frame = session.ring.push(Frame(b"synthetic", 80, 60, 0, meta={"display": 0, "meta_received": True}))
    sink = WireSink(session)
    sink.live_step = LiveStep(frame, mode)
    return session, sink, frame


def _type(text):
    cmd = parse_line(f"type {quote(text)}", width=80, height=60)
    assert isinstance(cmd, Command) and cmd.args["text"] == text
    return cmd


@pytest.mark.parametrize(
    "unit, repeat, scalars",
    [
        ("x", 1, 1),
        ("x", 201, 201),
        ("x", 202, 202),
        ("字", 500, 500),
        ("字", 534, 534),
        ("字", 535, 535),
        ("字", 950, 950),
        ("字", 1000, 1000),
        ("\r\n", 500, 500),
        ("\rX\n\t", 250, 1000),
        ("e\u0301", 500, 1000),
        ("🧑‍💻", 300, 900),
        ("🧭", 950, 950),
    ],
)
def test_wire_allows_the_paced_plan_and_readback(monkeypatch, unit, repeat, scalars):
    session, sink, frame = _wire(monkeypatch)
    cmd = _type(unit * repeat)
    gaps_ms = (scalars - 1) * 15
    deadlines = []
    elapsed_ms = 0
    session.clock.now = lambda: elapsed_ms / 1000

    async def request(key, kind, timeout, *, cmds):
        nonlocal elapsed_ms
        assert kind == "computer.commands" and key == session.cmd_id
        assert [item["line"] for item in cmds] == [cmd.raw]
        deadlines.append(timeout)
        # Simulate the existing 50 ms focused-field snapshot and 60 ms readback.
        arrival_ms = gaps_ms + 50 + 60
        elapsed_ms = min(round(timeout * 1000), arrival_ms)
        if elapsed_ms < arrival_ms:
            return None
        return {"ok": True, "observed": {"via": "hid-events"}}

    session.request = request

    async def run():
        try:
            result = await sink.execute(cmd, frame)
            assert result.error is None
            assert deadlines == [max(8, gaps_ms / 1000 + 5)]
            assert sink.live_step.acknowledged_at == (gaps_ms + 110) / 1000
            assert not sink.live_step.text_verified  # Delivery alone is not insertion proof.
        finally:
            await session.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "platform, mode, line, budget",
    [
        ("windows", "background", "type", 8.0),
        ("macos", "drive", "type", 8.0),
        ("linux", "drive", "type", 8.0),
        (None, "drive", "type", 19.985),  # Existing local-platform fallback on a Windows host.
        ("windows", "drive", "say", 8.0),
        ("windows", "drive", "wait 500", 8.0),
        ("windows", "drive", "wait 10000", 15.0),
        # timed_keys uses the last release time, even for simultaneous or unordered segments.
        ("windows", "drive", "timed_keys up:0:2500 d:0:2500", 8.0),
        ("macos", "drive", "timed_keys right:0:3000 up:2500:1500", 9.0),
        ("windows", "drive", "timed_keys right:2500:2500 up:0:500", 10.0),
    ],
)
def test_wire_uses_the_negotiated_typing_channel(monkeypatch, platform, mode, line, budget):
    session, sink, frame = _wire(monkeypatch, platform, mode)
    if line in {"type", "say"}:
        line += " " + quote("x" * 1000)
    cmd = parse_line(line)
    assert isinstance(cmd, Command)
    if cmd.verb == "timed_keys":
        session.capabilities.add("input.timed_keys.v1")
    deadlines = []

    async def request(key, kind, timeout, *, cmds):
        assert kind == "computer.commands" and [item["line"] for item in cmds] == [line]
        if cmd.verb == "timed_keys":
            assert "elapsed_credit_ms" not in cmds[0]
        deadlines.append(timeout)
        return {"ok": True}

    session.request = request

    async def run():
        try:
            result = await sink.execute(cmd, frame)
            assert result.error is None
            assert deadlines == [budget]
        finally:
            await session.close()

    asyncio.run(run())


@pytest.mark.parametrize("outcome", ["receipt", "timeout", "stop"])
def test_session_waits_for_a_paced_receipt_and_ignores_late_replies(monkeypatch, outcome):
    session, sink, frame = _wire(monkeypatch)
    cmd = _type("x" * 1000)
    dispatched = asyncio.Event()
    sent = []

    async def emit(kind, **data):
        if kind == "computer.commands":
            sent.extend(data["cmds"])
            dispatched.set()

    session.emit = emit

    async def run():
        try:
            loop = asyncio.get_running_loop()
            job = session.job = asyncio.create_task(sink.execute(cmd, frame))
            await asyncio.wait_for(dispatched.wait(), 1)
            assert session.cmd_id in session.pending
            reply = {"cmd_id": session.cmd_id, "ok": True, "observed": {"via": "hid-events"}}
            real_time = loop.time
            if outcome == "receipt":
                # A receipt at 15.1 s must outlast the old 8 s timer in Session.request.
                loop.call_later(15.1, session.resolve, session.cmd_id, reply)
                monkeypatch.setattr(loop, "time", lambda: real_time() + 15.2)
                assert (await asyncio.wait_for(job, 1)).error is None
                assert sink.live_step.acknowledged_at is not None and not sink.live_step.text_verified
                assert not session.pending and len(sent) == 1
                return
            if outcome == "stop":
                await session.stop()
                assert job.cancelled()
            else:
                # Move the loop past the actual Session.request timeout, without sleeping.
                monkeypatch.setattr(loop, "time", lambda: real_time() + 21)
                result = await asyncio.wait_for(job, 1)
                assert result.error == "no acknowledgement"
            assert not session.pending
            await session.receive(json.dumps({"type": "computer.command.results", "data": {"results": [reply]}}))
            assert sink.live_step.sent and not sink.live_step.not_executed
            assert sink.live_step.acknowledged_at is None and not session.acted
            assert sink.live_step.error == "no_ack"
            # A second call with the same LiveStep cannot post an unknown write again.
            assert (await sink.execute(cmd, frame)).error
            assert [item["line"] for item in sent] == [cmd.raw]
        finally:
            await session.close()

    asyncio.run(run())


@pytest.mark.parametrize("size", [1000, 1001])
def test_refusal_or_missing_ack_stops_the_batch_before_repeat_and_submit(monkeypatch, size):
    session, _, frame = _wire(monkeypatch)
    line = _type("x" * size).raw
    sent = []

    async def request(key, kind, timeout, *, cmds):
        sent.append((cmds[0]["line"], timeout))
        return None

    session.request = request

    async def run():
        try:
            brain = session.brain(direct=True)
            await brain.raw([line, line, "press return"], frame=frame)
            if size == 1001:
                assert session.serial == 0 and sent == []
                assert brain.timings[0].extra["type_too_long"]
            else:
                assert session.serial == 1 and sent == [(line, 19.985)]
                assert brain.killswitch.stopped
                assert brain.timings[0].extra["error"] == "no acknowledgement"
            assert not session.acted
        finally:
            await session.close()

    asyncio.run(run())
