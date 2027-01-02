"""Connection-local diagnostics with a virtual loop clock and an in-memory peer."""

import asyncio
import base64
import json
import logging
from unittest.mock import AsyncMock, Mock

import pytest

from freefall.agent_trace import sanitize_agent_trace_line
from freefall.stardive.adapters import qwen_realtime as wire
from freefall.stardive.context import ContextManager
from freefall.stardive.lazy_transport import LazyTransport

_FIELDS = ("transport_ms", "session_created_ms", "config_wait_ms", "config_ack_ms")


def _records(capsys):
    records = []
    for line in capsys.readouterr().err.splitlines():
        if "ev=connection" not in line:
            continue
        assert sanitize_agent_trace_line(line) == line
        fields = dict(t.split("=", 1) for t in line.split()[1:])
        assert set(fields) == {"ts", "agent", "ev", *_FIELDS}
        assert fields["agent"] == "stardive"
        records.append(tuple(int(fields[k]) for k in _FIELDS))
    return records


class _Peer:
    def __init__(self, *events):
        self.events = iter(events or ("session.created", "session.updated"))
        self.sent = []
        self.close = AsyncMock()

    async def recv(self):
        event = next(self.events)
        if callable(event):
            event = await event()
        if isinstance(event, BaseException):
            raise event
        self.advance(17 if event == "session.created" else 31)
        return json.dumps(event if isinstance(event, dict) else {"type": event})

    async def send(self, raw):
        self.advance(29)
        self.sent.append(json.loads(raw))


def _virtual(monkeypatch, *peers):
    # 11 ms to connect, 17 to receive created, 23 per local config build,
    # 29 per send and 31 per config acknowledgement.
    now = 0

    def advance(ms):
        nonlocal now
        now += ms

    monkeypatch.setattr(asyncio.get_running_loop(), "time", lambda: now / 1000)
    updates = wire._session_update

    def serialize(*args, **kwargs):
        advance(23)
        return updates(*args, **kwargs)

    monkeypatch.setattr(wire, "_session_update", serialize)
    available = iter(peers)

    async def dial():
        advance(11)
        peer = next(available)
        peer.advance = advance
        return peer

    adapter = wire.QwenRealtimeAdapter("offline", send_timeout_s=2.5)
    monkeypatch.setattr(adapter, "_dial", AsyncMock(side_effect=dial))
    return adapter


@pytest.mark.parametrize("native", [False, True])
def test_cold_warm_switch_and_reset(monkeypatch, capsys, native):
    async def run():
        first = _Peer("session.created", "session.updated", "session.updated", "session.updated")
        second = _Peer()
        a = _virtual(monkeypatch, first, second)
        timeouts = []
        timeout = asyncio.timeout

        def bounded(seconds):
            timeouts.append(seconds)
            return timeout(seconds)

        monkeypatch.setattr(asyncio, "timeout", bounded)
        start = a.open_native_vad if native else a.open
        switch = a.open if native else a.open_native_vad
        await start("original")
        await start("original")
        await a.update_system_prompt("changed")
        await switch("changed")
        assert a._dial.await_count == 1
        assert timeouts == [10, 2.5, 8, 2.5, 5, 2.5, 5]
        assert [e["type"] for e in first.sent] == ["session.update"] * 3
        assert [e["session"]["instructions"] for e in first.sent] == ["original", "changed", "changed"]
        assert [bool(e["session"]["turn_detection"]) for e in first.sent] == [native, native, not native]
        assert _records(capsys) == [(11, 17, 23, 60)]
        await a.reset_session("replacement")
        assert a._dial.await_count == 2
        assert _records(capsys) == [(11, 17, 23, 60)]
        await a.close()
        for peer in (first, second):
            peer.close.assert_awaited_once()

    asyncio.run(run())


@pytest.mark.parametrize("native", [False, True])
def test_first_send_to_last_ack_across_prompt_revision(monkeypatch, capsys, native):
    async def run():
        async def revised():
            await a.update_system_prompt("new")
            return "session.updated"

        peer = _Peer("session.created", revised, "session.updated")
        a = _virtual(monkeypatch, peer)
        await (a.open_native_vad if native else a.open)("old")
        assert [e["session"]["instructions"] for e in peer.sent] == ["old", "new"]
        assert a._acked_system_prompt == "new" and a._ws is peer
        assert _records(capsys) == [(11, 17, 23, 60 + 83)]
        await a.close()

    asyncio.run(run())


def test_voice_fallback_includes_rejected_configs_once(monkeypatch, capsys):
    async def run():
        peer = _Peer(
            "session.created",
            {"type": "error", "error": {"code": "InvalidParameter"}},
            {"type": "session.updated", "session": {"turn_detection": None}},
            "session.updated",
        )
        a = _virtual(monkeypatch, peer)
        await a.open_native_vad("voice")
        configs = [e["session"] for e in peer.sent]
        assert [c["turn_detection"]["type"] for c in configs] == ["semantic_vad_ec", "semantic_vad_ec", "semantic_vad"]
        assert ["input_audio_transcription" in c for c in configs] == [True, False, True]
        assert _records(capsys) == [(11, 17, 23, 60 + 2 * 83)]
        await a.close()

    asyncio.run(run())


@pytest.mark.parametrize("voice", [False, True])
def test_lazy_turn_keeps_old_dial_and_scope_checks(monkeypatch, capsys, caplog, voice):
    async def run():
        peer = _Peer("session.created", "session.updated", "response.done")
        a = _virtual(monkeypatch, peer)
        ctx = ContextManager("system")
        permissions = []

        def allowed(epoch, uid):
            permissions.append((epoch, uid))
            return uid == 2

        live = LazyTransport(a, ctx, allowed=allowed)
        try:
            with pytest.raises(PermissionError):
                await live.send(1, 1, 0, b"aa")
            a._dial.assert_not_awaited()
            if voice:
                await live.send(2, 2, 0, b"aa")
                await live.commit(2, 2, audio_pcm=b"aa")
            else:
                await live.commit(2, 2, user_text="synthetic")
            assert permissions == [(1, 1)] + [(2, 2)] * (8 if voice else 6)
            config = dict(modalities=["text"], instructions="system", input_audio_format="pcm16", turn_detection=None)
            audio = base64.b64encode(b"aa" if voice else bytes(1280)).decode()
            expected = [
                {"type": "session.update", "session": config},
                {"type": "input_audio_buffer.append", "audio": audio},
            ]
            if not voice:
                item = dict(type="message", role="user", content=[{"type": "input_text", "text": "synthetic"}])
                expected.append({"type": "conversation.item.create", "item": item})
            assert peer.sent == [*expected, {"type": "input_audio_buffer.commit"}, {"type": "response.create"}]
            assert "dial_ms=111.0" in caplog.text
            assert _records(capsys) == [(11, 17, 23, 60)]
        finally:
            await live.close()
            ctx.store.close()

    caplog.set_level(logging.INFO, logger="freefall.stardive.lazy_transport")
    asyncio.run(run())


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("stage", ["dial", "created", "send", "updated", "cancel"])
def test_interrupted_handshake_then_reopen(monkeypatch, capsys, native, stage):
    async def run():
        event = asyncio.CancelledError() if stage == "cancel" else OSError()
        old = _Peer(event) if stage == "created" else _Peer("session.created", event)
        new = _Peer()
        a = _virtual(monkeypatch, new) if stage == "dial" else _virtual(monkeypatch, old, new)
        if stage == "send":
            old.send = AsyncMock(side_effect=event)
        start = a.open_native_vad if native else a.open
        if stage == "dial":
            dial = a._dial.side_effect
            a._dial.side_effect = event
        with pytest.raises(type(event)):
            await start("aborted")
        if stage == "dial":
            a._dial.side_effect = dial
        else:
            old.close.assert_awaited_once()
        assert _records(capsys) == [] and a._ws is None
        await start("ready")
        assert _records(capsys) == [(11, 17, 23, 60)]
        await a.close()

    asyncio.run(run())


@pytest.mark.parametrize("native", [False, True])
def test_immediate_cancellation_and_late_ack_after_replacement(monkeypatch, capsys, native):
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()

        async def late():
            entered.set()
            await release.wait()
            return "session.updated"

        old = _Peer("session.created", late)
        new = _Peer()
        a = _virtual(monkeypatch, old, new)
        connect = a._connect_native_vad if native else a._connect
        cancelled = asyncio.create_task(connect("never"))
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        a._dial.assert_not_awaited()
        stale = asyncio.create_task(connect("abandoned"))
        await entered.wait()
        assert a.detach_socket() is old
        await connect("new")
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await stale
        assert a._ws is new and a._acked_system_prompt == "new"
        assert _records(capsys) == [(11, 17, 23, 60)]
        await a.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "stamp", [17.051, None, True, "1", 17.01, 17.2, float("nan"), float("inf"), 10**400, OSError()]
)
def test_clock_is_bound_once_and_invalid_samples_never_become_zero(monkeypatch, capsys, stamp):
    async def run():
        peer = _Peer()
        a = _virtual(monkeypatch, peer)
        loop = asyncio.get_running_loop()
        original_clock, dial = loop.time, a._dial

        async def switch_clocks():
            # A lookup after this point would use a different clock domain.
            monkeypatch.setattr(loop, "time", original_clock)
            return await dial()

        monkeypatch.setattr(a, "_dial", switch_clocks)
        monkeypatch.setattr(loop, "time", Mock(side_effect=[17.0, 17.011, 17.028, stamp, 17.111]))
        await a.open("unchanged")
        assert a._ws is peer and len(peer.sent) == 1
        assert _records(capsys) == ([(11, 17, 23, 60)] if stamp == 17.051 else [])
        await a.close()

    asyncio.run(run())


@pytest.mark.parametrize("native", [False, True])
def test_diagnostic_sink_error_does_not_change_connection(monkeypatch, capsys, native):
    async def run():
        peer = _Peer()
        a = _virtual(monkeypatch, peer)
        sink = Mock(side_effect=OSError())
        monkeypatch.setattr(wire, "emit_agent_trace", sink)
        start = a.open_native_vad if native else a.open
        await start("ready")
        await start("ready")
        sink.assert_called_once()
        assert a._ws is peer and a._acked_system_prompt == "ready"
        assert len(peer.sent) == 1 and _records(capsys) == []
        peer.close.assert_not_awaited()
        await a.close()

    asyncio.run(run())


@pytest.mark.parametrize("native", [False, True])
def test_disconnect_before_ack_does_not_report_ready(monkeypatch, capsys, native):
    async def run():
        async def closing():
            peer.close_code = 1001
            return "session.updated"

        peer = _Peer("session.created", closing)
        a = _virtual(monkeypatch, peer)
        await (a.open_native_vad if native else a.open)("closing")
        assert not _records(capsys)
        await a.close()

    asyncio.run(run())
