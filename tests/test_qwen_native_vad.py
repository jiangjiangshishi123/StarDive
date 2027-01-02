"""Offline end-to-end tests for thin local FireRedVAD onset + DashScope native `semantic_vad_ec`."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import struct
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("numpy")

from freefall.audio import local_speech  # noqa: E402
from freefall.audio.silero import SileroDetector  # noqa: E402
from freefall.config import Config  # noqa: E402
from freefall.live.qwen_direct import QwenDirectLiveAgent  # noqa: E402
from freefall.live.qwen_native_vad import QwenNativeVadDuplex  # noqa: E402
from freefall.stardive.adapters import qwen_realtime  # noqa: E402
from freefall.stardive.adapters.qwen_realtime import QwenRealtimeAdapter, normalize_native_vad  # noqa: E402
from freefall.stardive.audio_gate import AudioGate  # noqa: E402
from test_mac_speaker_lock import OTHER, OWNER, make_lock  # noqa: E402
from test_qwen_live_control import Client  # noqa: E402


def _tone(level: int) -> bytes:
    return struct.pack("<480h", *(int(level * math.sin(i * math.pi / 30)) for i in range(480)))


VOICE = _tone(3000)
SILENCE = bytes(960)


async def _until(predicate, *, timeout_s: float = 4.0) -> None:
    async with asyncio.timeout(timeout_s):
        while not predicate():
            await asyncio.sleep(0.005)


class _NativeVadPeer:
    """Fake DashScope WebSocket speaking both `semantic_vad_ec` and manual follow-up turns."""

    def __init__(
        self,
        *,
        vad_replies: list[dict[str, object]] | None = None,
        manual_replies: list[str] | None = None,
        reject_vads: set[str] | None = None,
        reject_transcription: bool = False,
        ignore_vad_audio: bool = False,
        vad_trigger_audio_bytes: int = 3200,
        hold_manual_event: asyncio.Event | None = None,
    ) -> None:
        self.vad_replies = list(vad_replies or [])
        self.manual_replies = list(manual_replies or [])
        self.reject_vads = set(reject_vads or ())
        self.reject_transcription = reject_transcription
        self.ignore_vad_audio = ignore_vad_audio
        self.vad_trigger_audio_bytes = vad_trigger_audio_bytes
        self.hold_manual_event = hold_manual_event
        self.sent: list[dict] = []
        self.closed = 0
        self.inbox: asyncio.Queue[str] = asyncio.Queue()
        self.inbox.put_nowait(json.dumps({"type": "session.created"}))
        self.turn_detection: dict | None = None
        self._buf_bytes = 0
        self._vad_triggered = False
        self._item_seq = 0
        self._pending_tasks: list[asyncio.Task] = []

    def _next_item_id(self, prefix: str = "item") -> str:
        self._item_seq += 1
        return f"{prefix}_{self._item_seq}"

    async def send(self, raw: str | bytes) -> None:
        ev = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        self.sent.append(ev)
        et = ev.get("type")
        if et == "session.update":
            sess = ev.get("session") or {}
            td = sess.get("turn_detection")
            asr = sess.get("input_audio_transcription")
            td_type = td.get("type") if isinstance(td, dict) else None
            if td_type in self.reject_vads:
                self.inbox.put_nowait(
                    json.dumps({"type": "error", "error": {"code": "InvalidParameter", "message": f"bad {td_type}"}})
                )
                return
            if asr is not None and self.reject_transcription:
                self.inbox.put_nowait(
                    json.dumps({"type": "error", "error": {"code": "InvalidParameter", "message": "asr disabled"}})
                )
                return
            self.turn_detection = td
            self._buf_bytes = 0
            self._vad_triggered = False
            self.inbox.put_nowait(json.dumps({"type": "session.updated", "session": sess}))
        elif et == "input_audio_buffer.clear":
            self._buf_bytes = 0
            self._vad_triggered = False
        elif et == "input_audio_buffer.append":
            chunk = base64.b64decode(ev["audio"])
            self._buf_bytes += len(chunk)
            if (
                self.turn_detection is not None
                and not self.ignore_vad_audio
                and not self._vad_triggered
                and self._buf_bytes >= self.vad_trigger_audio_bytes
            ):
                self._vad_triggered = True
                # Emit speech_started immediately; trigger speech_stopped + response once
                # either a silent tail arrives or immediately if configured.
                self.inbox.put_nowait(json.dumps({"type": "input_audio_buffer.speech_started"}))
                spec = self.vad_replies.pop(0) if self.vad_replies else {"reply": "done ok\n"}
                if spec.get("trigger_on_silence_bytes"):
                    self._pending_vad_spec = spec
                else:
                    self._emit_vad_completion(spec)
            elif (
                self.turn_detection is not None
                and self._vad_triggered
                and getattr(self, "_pending_vad_spec", None) is not None
            ):
                spec = self._pending_vad_spec
                # Check whether this chunk is silence.
                if not any(chunk):
                    spec["_seen_silence"] = int(spec.get("_seen_silence", 0)) + len(chunk)
                    if spec["_seen_silence"] >= int(spec["trigger_on_silence_bytes"]):
                        self._pending_vad_spec = None
                        self._emit_vad_completion(spec)
        elif et == "input_audio_buffer.commit":
            iid = self._next_item_id("audio")
            self.inbox.put_nowait(json.dumps({"type": "input_audio_buffer.committed", "item_id": iid}))
        elif et == "response.create":
            reply = self.manual_replies.pop(0) if self.manual_replies else "done ok\n"
            if self.hold_manual_event is not None:
                hold = self.hold_manual_event
                self.hold_manual_event = None

                async def _delayed():
                    await hold.wait()
                    self._emit_manual_response(reply)

                self._pending_tasks.append(asyncio.create_task(_delayed()))
            else:
                self._emit_manual_response(reply)
        elif et == "response.cancel":
            for t in self._pending_tasks:
                t.cancel()
            self._pending_tasks.clear()

    def _emit_vad_completion(self, spec: dict[str, object]) -> None:
        iid = self._next_item_id("vad_audio")
        out_id = self._next_item_id("vad_out")
        self.inbox.put_nowait(json.dumps({"type": "input_audio_buffer.speech_stopped"}))
        self.inbox.put_nowait(json.dumps({"type": "input_audio_buffer.committed", "item_id": iid}))
        self.inbox.put_nowait(json.dumps({"type": "conversation.item.created", "item": {"id": iid, "role": "user"}}))
        if transcript := spec.get("transcript"):
            self.inbox.put_nowait(
                json.dumps(
                    {
                        "type": "conversation.item.input_audio_transcription.delta",
                        "item_id": iid,
                        "text": str(transcript)[:2],
                        "stash": str(transcript)[2:],
                    }
                )
            )
            self.inbox.put_nowait(
                json.dumps(
                    {
                        "type": "conversation.item.input_audio_transcription.completed",
                        "item_id": iid,
                        "transcript": str(transcript),
                    }
                )
            )
        self.inbox.put_nowait(json.dumps({"type": "response.created"}))
        reply = str(spec.get("reply") or "")
        if reply:
            self.inbox.put_nowait(json.dumps({"type": "response.text.delta", "delta": reply}))
        self.inbox.put_nowait(
            json.dumps(
                {
                    "type": "response.done",
                    "response": {
                        "status": "completed",
                        "output": [{"id": out_id}],
                        "usage": {"input_tokens": 120, "output_tokens": 12},
                    },
                }
            )
        )

    def _emit_manual_response(self, reply: str) -> None:
        out_id = self._next_item_id("man_out")
        self.inbox.put_nowait(json.dumps({"type": "response.text.delta", "delta": reply}))
        self.inbox.put_nowait(
            json.dumps(
                {
                    "type": "response.done",
                    "response": {
                        "status": "completed",
                        "output": [{"id": out_id}],
                        "usage": {"input_tokens": 140, "output_tokens": 10},
                    },
                }
            )
        )

    async def recv(self) -> str:
        return await self.inbox.get()

    async def close(self) -> None:
        self.closed += 1
        for t in self._pending_tasks:
            t.cancel()
        self._pending_tasks.clear()


class _MicFeeder:
    def __init__(self, agent: QwenDirectLiveAgent) -> None:
        self.agent = agent
        self.now = 0.0

    async def feed(self, count: int, packet: bytes = VOICE) -> None:
        for _ in range(count):
            self.now += 0.02
            self.agent.feed_audio_packet(packet, round(self.now * 50), self.now)
            await asyncio.sleep(0)
        assert self.agent.native_vad is not None
        await self.agent.native_vad.events.join()


class _RecordingClient(Client):
    def __init__(self, outcome: str = "success") -> None:
        super().__init__(outcome)
        self.all_events: list[dict] = []

    async def send(self, raw: str) -> None:
        self.all_events.append(json.loads(raw))
        msg = self.all_events[-1]
        d = msg["data"]
        if msg["type"] == "live.state":
            self.states.append(d)
        if msg["type"] == "live.transcript":
            self.answers.append(d["text"])
        if msg["type"] != "computer.commands":
            return
        for item in d["cmds"]:
            self.commands.append(item["line"])
            self.sent.set()
            if self.outcome == "takeover":
                return
            if self.outcome == "missing":
                self.session.resolve(item["cmd_id"], None)
                return
            failed = self.outcome == "refused"
            result = {"cmd_id": item["cmd_id"], "ok": not failed}
            if failed:
                result["error"] = "stale_target"
            await self.session.receive(json.dumps({"type": "computer.command.results", "data": {"results": [result]}}))
            if self.outcome in {"success", "refused"}:
                next_seq = max(self.session.ring.seq + 1, len(self.commands) + 1)
                asyncio.get_running_loop().call_soon(self.frame, next_seq)


@asynccontextmanager
async def _native_live(
    monkeypatch,
    peers: list[_NativeVadPeer],
    *,
    lock=None,
    client=None,
    vad_type: str = "semantic_vad_ec",
    unstarted_silence_ms: int = 3500,
    frame_sync_interval_s: float = 1.0,
    hot_tail_s: float = 30.0,
    clock=None,
):
    dial = AsyncMock(side_effect=peers)
    monkeypatch.setattr(qwen_realtime, "ws_connect", dial)
    # Fail loudly if local SenseVoice is ever touched in native VAD mode.
    monkeypatch.setattr(
        local_speech,
        "LocalTranscription",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("local SenseVoice must not run in native VAD mode")),
    )
    client = client or _RecordingClient("success")
    mic_holder: list[_MicFeeder | None] = [None]
    gate = AudioGate(
        SileroDetector(probability=lambda pcm: 1.0 if any(pcm) else 0.0),
        clock=lambda: mic_holder[0].now if mic_holder[0] else 0.0,
    )
    adapter = QwenRealtimeAdapter("offline", max_hot_ws_turns=4)
    agent = client.session.live = QwenDirectLiveAgent(
        client.session,
        adapter=adapter,
        db_path=":memory:",
        audio_gate=gate,
        speaker_lock=lock,
        stream_audio_live=True,
        heartbeat_s=0.1,
        native_vad=vad_type,
    )
    assert agent.duplex is None
    assert isinstance(agent.native_vad, QwenNativeVadDuplex)
    agent.native_vad.unstarted_silence_ms = unstarted_silence_ms
    agent.native_vad.frame_sync_interval_s = frame_sync_interval_s
    agent.native_vad.hot_tail_s = hot_tail_s
    if clock is not None:
        agent.native_vad.clock = clock
    mic = _MicFeeder(agent)
    mic_holder[0] = mic
    await agent.start()
    client.frame(1)
    try:
        async with asyncio.timeout(20):
            yield agent, client, mic, dial
    finally:
        await agent.close()


def test_normalize_native_vad_values():
    assert normalize_native_vad(None) is None
    assert normalize_native_vad(False) is None
    assert normalize_native_vad("0") is None
    assert normalize_native_vad("manual") is None
    assert normalize_native_vad("off") is None
    assert normalize_native_vad(True) == "semantic_vad_ec"
    assert normalize_native_vad("1") == "semantic_vad_ec"
    assert normalize_native_vad("semantic_vad_ec") == "semantic_vad_ec"
    assert normalize_native_vad("semantic_vad") == "semantic_vad"
    assert normalize_native_vad("server_vad") == "server_vad"


def test_quiet_room_zero_dial_and_zero_upload(monkeypatch):
    async def run():
        peer = _NativeVadPeer()
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, dial):
            await mic.feed(200, SILENCE)
            # Short 4-frame burst (< 100 ms onset requirement) must not open gate or dial.
            await mic.feed(4, VOICE)
            await mic.feed(20, SILENCE)
            assert not dial.called
            assert not peer.sent
            assert agent.stats["turns"] == 0
            assert not client.commands

    asyncio.run(run())


def test_native_semantic_vad_ec_frame_sync_long_pause_and_zero_user_echo(monkeypatch):
    async def run():
        # Wait for 1.2s of silence (60 x 20ms = 38,400 bytes) before server semantic_vad_ec closes,
        # proving local FireRedVAD does NOT truncate mid-sentence pauses at 600 ms.
        fake_now = [100.0]
        peer = _NativeVadPeer(
            vad_replies=[
                {
                    "reply": "click 500 500\ndone 已点击\n",
                    "transcript": "帮我点一下中间那个按钮",
                    "trigger_on_silence_bytes": 38_400,
                }
            ],
            vad_trigger_audio_bytes=3200,
        )
        # Keep production 1.0s frame_sync_interval_s and drive time with a deterministic clock (C1/S11).
        async with _native_live(monkeypatch, [peer], frame_sync_interval_s=1.0, clock=lambda: fake_now[0]) as (
            agent,
            client,
            mic,
            dial,
        ):
            # Speak 200 ms -> gate opens, WS dials with semantic_vad_ec, sends audio then frame 1.
            await mic.feed(10, VOICE)
            await _until(lambda: any(e["type"] == "input_image_buffer.append" for e in peer.sent))
            assert dial.call_count == 1

            # Verify session.update negotiated semantic_vad_ec + internal qwen3-asr-flash-realtime.
            updates = [e["session"] for e in peer.sent if e["type"] == "session.update"]
            assert updates[0]["modalities"] == ["text"]
            assert updates[0]["turn_detection"] == {"type": "semantic_vad_ec"}
            assert updates[0]["input_audio_transcription"] == {"model": "qwen3-asr-flash-realtime"}

            # Verify first audio append came strictly BEFORE first image append (DashScope rule).
            first_audio_idx = next(i for i, e in enumerate(peer.sent) if e["type"] == "input_audio_buffer.append")
            first_image_idx = next(i for i, e in enumerate(peer.sent) if e["type"] == "input_image_buffer.append")
            assert first_audio_idx < first_image_idx

            # Mid-sentence 800 ms pause (40 silent frames):
            # - At +0.99s (< 1.0s rate limit), changed frame 2 must NOT be uploaded.
            fake_now[0] = 100.99
            await mic.feed(40, SILENCE)
            client.frame(2)
            await asyncio.sleep(0.02)
            assert sum(1 for e in peer.sent if e["type"] == "input_image_buffer.append") == 1

            # - At +1.01s (>= 1.0s rate limit), changed frame 3 IS uploaded; identical JPEG frame 4 is skipped.
            fake_now[0] = 101.01
            client.frame(3)
            await _until(lambda: sum(1 for e in peer.sent if e["type"] == "input_image_buffer.append") == 2)
            fake_now[0] = 102.50
            from test_qwen_live_control import HEADER

            same_jpeg = client.session.ring.newest().jpeg
            client.session.media(HEADER.pack(1, 4.0, 4) + same_jpeg)
            await asyncio.sleep(0.02)
            assert sum(1 for e in peer.sent if e["type"] == "input_image_buffer.append") == 2
            assert agent.native_vad.current is not None and agent.native_vad.current.raw_frame.seq == 3
            assert not client.commands

            # Continue speaking, then pause long enough for server semantic_vad_ec to emit speech_stopped.
            await mic.feed(10, VOICE)
            await mic.feed(70, SILENCE)
            await _until(lambda: agent.turn is not None and agent.turn.done())

            # Verify single-step native VAD turn completed cleanly without any manual commit/create.
            assert client.commands == ["click 320 200"]
            # ADR 0002: native user transcription is internal only; never echoed as live.transcript(role=user).
            user_transcripts = [
                e
                for e in client.all_events
                if e.get("type") == "live.transcript" and e.get("data", {}).get("role") == "user"
            ]
            assert not user_transcripts
            # Turn 0 itself never sent manual input_audio_buffer.commit before speech_stopped.
            first_vad_turn_end = next(
                i
                for i, e in enumerate(peer.sent)
                if e["type"] == "session.update" and e["session"]["turn_detection"] is None
            )
            assert not any(
                e["type"] in ("input_audio_buffer.commit", "response.create") for e in peer.sent[:first_vad_turn_end]
            )

    asyncio.run(run())


def test_multistep_switches_between_semantic_vad_ec_and_manual_on_same_ws(monkeypatch):
    async def run():
        peer = _NativeVadPeer(
            vad_replies=[
                {"reply": "click 500 500\n", "transcript": "先点这里再继续"},
                {"reply": "ask 还要做别的吗\n", "transcript": "看看结果"},
            ],
            manual_replies=["done 两步已完成\n"],
            vad_trigger_audio_bytes=3200,
        )
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, dial):
            # Utterance 1: Step 0 (semantic_vad_ec) clicks, Step 1 (manual visual follow-up) finishes.
            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn is not None and agent.turn.done() and agent.stats["steps"] >= 2)
            assert dial.call_count == 1
            assert client.commands == ["click 320 200"]

            updates = [e["session"]["turn_detection"] for e in peer.sent if e["type"] == "session.update"]
            # Handshake -> semantic_vad_ec; Step 1 visual follow-up -> None (manual).
            assert updates == [{"type": "semantic_vad_ec"}, None]

            # Utterance 2 on the SAME warm socket switches back to semantic_vad_ec!
            await mic.feed(12, VOICE)
            await _until(lambda: agent.stats["turns"] >= 2 and agent.turn is not None and agent.turn.done())
            assert dial.call_count == 1
            updates = [e["session"]["turn_detection"] for e in peer.sent if e["type"] == "session.update"]
            assert updates == [{"type": "semantic_vad_ec"}, None, {"type": "semantic_vad_ec"}]

    asyncio.run(run())


def test_handshake_fallback_ladder_when_semantic_vad_ec_unsupported(monkeypatch):
    async def run():
        peer = _NativeVadPeer(
            vad_replies=[{"reply": "done 降级成功\n"}],
            reject_vads={"semantic_vad_ec", "semantic_vad"},
            reject_transcription=True,
            vad_trigger_audio_bytes=3200,
        )
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, dial):
            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn is not None and agent.turn.done())
            assert dial.call_count == 1
            assert agent.adapter.active_vad_type == "server_vad"
            updates = [e["session"] for e in peer.sent if e["type"] == "session.update"]
            assert updates[-1]["turn_detection"] == {"type": "server_vad", "silence_duration_ms": 1000}
            assert "input_audio_transcription" not in updates[-1]

    asyncio.run(run())


def test_noise_filtered_by_semantic_vad_ec_retires_socket_cleanly(monkeypatch):
    async def run():
        peer = _NativeVadPeer(ignore_vad_audio=True)
        async with _native_live(
            monkeypatch,
            [peer],
            unstarted_silence_ms=600,
            hot_tail_s=5.0,
        ) as (agent, client, mic, dial):
            await mic.feed(8, VOICE)
            await _until(lambda: any(e["type"] == "input_audio_buffer.append" for e in peer.sent))
            # 35 silent frames = 700 ms > 600 ms unstarted_silence_ms -> retire socket & close local gate (S2).
            await mic.feed(35, SILENCE)
            await _until(lambda: peer.closed >= 1)
            assert agent.native_vad.gate.state == "closed"
            assert agent.stats["turns"] == 0
            assert not client.commands

    asyncio.run(run())


def test_speaker_lock_blocks_non_owner_zero_upload_and_accepts_owner(monkeypatch):
    async def run():
        current_vec = [OTHER]
        lock = make_lock(lambda _: current_vec[0], upload_policy="strict_zero_upload")
        peer = _NativeVadPeer(
            vad_replies=[{"reply": "click 500 500\ndone 机主指令\n", "transcript": "请点击中间的按钮"}],
            vad_trigger_audio_bytes=3200,
        )
        async with _native_live(monkeypatch, [peer], lock=lock) as (agent, client, mic, dial):
            # Non-owner speaks 1.2s -> rejected locally with ZERO WS dial and ZERO upload.
            await mic.feed(60, VOICE)
            await mic.feed(10, SILENCE)
            assert not dial.called
            assert not peer.sent
            assert not client.commands

            # Owner speaks 1.2s -> verified, dials WS, uploads, executes click.
            current_vec[0] = OWNER
            await mic.feed(60, VOICE)
            await _until(lambda: agent.turn is not None and agent.turn.done())
            assert dial.call_count == 1
            assert client.commands == ["click 320 200"]

    asyncio.run(run())


def test_barge_in_while_busy_interrupts_in_flight_step_and_steers(monkeypatch):
    async def run():
        hold_step1 = asyncio.Event()
        peer1 = _NativeVadPeer(
            vad_replies=[{"reply": "click 500 500\n", "transcript": "请点击中间的按钮"}],
            manual_replies=["click 900 900\n"],
            hold_manual_event=hold_step1,
            vad_trigger_audio_bytes=3200,
        )
        peer2 = _NativeVadPeer(
            vad_replies=[{"reply": "done 已按新指令停止\n"}],
            vad_trigger_audio_bytes=3200,
        )
        async with _native_live(monkeypatch, [peer1, peer2]) as (agent, client, mic, dial):
            # Start Turn 1 -> Step 0 clicks, then stalls in Step 1 waiting on hold_step1.
            await mic.feed(12, VOICE)
            await _until(lambda: any(e["type"] == "response.create" for e in peer1.sent))
            assert client.commands == ["click 320 200"]
            assert agent._busy is True

            # User barges in while Step 1 is in-flight!
            await mic.feed(12, VOICE)
            await _until(lambda: agent.stats["turns"] >= 2 and not agent._busy)

            # Step 1's stale `click 900 900` never executed, and barge-in turn ran cleanly.
            assert client.commands == ["click 320 200"]
            assert agent.stats["barge_ins"] >= 1
            all_created_texts = [
                c.get("text", "")
                for p in (peer1, peer2)
                for e in p.sent
                if e["type"] == "conversation.item.create"
                for c in (e.get("item") or {}).get("content") or ()
            ]
            assert any("VOICE BARGE-IN" in t for t in all_created_texts)

    asyncio.run(run())


def test_pending_confirm_isolates_pixels_in_native_vad(monkeypatch):
    async def run():
        from freefall.live.qwen_direct import _PendingConfirm
        from freefall.stardive.dsl import ActionCommand

        peer = _NativeVadPeer(vad_replies=[{"reply": "confirm_deny\n"}], vad_trigger_audio_bytes=3200)
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, dial):
            agent._pending_confirm = _PendingConfirm(
                token="tok-1",
                summary="点击删除按钮",
                cmd=ActionCommand(verb="click", args={"x": 500, "y": 500}, raw="click 500 500"),
                line="click 320 200",
                mode="drive",
                sensitive_intent=True,
                goal_text="删除",
                created_at=0.0,
            )
            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn is not None and agent.turn.done())

            # Strictly zero screen frames sent while confirmation was pending.
            assert not any(e["type"] == "input_image_buffer.append" for e in peer.sent)
            assert agent._pending_confirm is None
            assert not client.commands

    asyncio.run(run())


def test_session_macos_enables_native_vad_by_default_and_env_override(monkeypatch, tmp_path):
    async def run():
        s = Client("success").session
        s.owner = True
        s.platform = "macos"
        s.capabilities.add("seed.direct")
        s.cfg.data_dir = str(tmp_path)
        monkeypatch.setattr(Config, "api_key", lambda *args: "offline")

        monkeypatch.delenv("STARDIVE_NATIVE_VAD", raising=False)
        await s.live_start("qwen-direct:qwen3.8-omni-flash-realtime")
        try:
            assert isinstance(s.live.native_vad, QwenNativeVadDuplex)
            assert s.live.native_vad.vad_type == "semantic_vad_ec"
            assert s.live.duplex is None
        finally:
            await s.live_stop()

        monkeypatch.setenv("STARDIVE_NATIVE_VAD", "0")
        await s.live_start("qwen-direct:qwen3.8-omni-flash-realtime")
        try:
            assert s.live.native_vad is None
            assert s.live.duplex is not None
        finally:
            await s.live_stop()

    asyncio.run(run())


def test_confirm_cancel_transcript_overrides_model_confirm_allow(monkeypatch):
    """S1: Explicit voice denial ('取消') must block confirm_allow even if the model emits confirm_allow."""

    async def run():
        from freefall.live.qwen_direct import _PendingConfirm
        from freefall.stardive.dsl import ActionCommand

        peer = _NativeVadPeer(
            vad_replies=[{"transcript": "取消", "reply": "confirm_allow\n"}],
            vad_trigger_audio_bytes=3200,
        )
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, _dial):
            agent._pending_confirm = _PendingConfirm(
                token="tok-cancel-1",
                summary="点击删除按钮",
                cmd=ActionCommand(verb="click", args={"x": 500, "y": 500}, raw="click 500 500"),
                line="click 320 200",
                mode="drive",
                sensitive_intent=True,
                goal_text="删除",
                created_at=0.0,
            )
            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn is not None and agent.turn.done())
            assert not client.commands
            assert agent._pending_confirm is None
            assert any("已取消" in ans for ans in client.answers)

    asyncio.run(run())


def test_noise_abort_retires_socket_so_late_confirm_cannot_bleed(monkeypatch):
    """S2: Late events on an aborted noise turn must never leak onto the next confirmation turn."""

    async def run():
        from freefall.live.qwen_direct import _PendingConfirm
        from freefall.stardive.dsl import ActionCommand

        peer1 = _NativeVadPeer(ignore_vad_audio=True)
        peer2 = _NativeVadPeer(vad_replies=[{"reply": "confirm_deny\n"}], vad_trigger_audio_bytes=3200)
        async with _native_live(monkeypatch, [peer1, peer2], unstarted_silence_ms=600) as (agent, client, mic, dial):
            agent._pending_confirm = _PendingConfirm(
                token="tok-bleed-1",
                summary="点击删除按钮",
                cmd=ActionCommand(verb="click", args={"x": 500, "y": 500}, raw="click 500 500"),
                line="click 320 200",
                mode="drive",
                sensitive_intent=True,
                goal_text="删除",
                created_at=0.0,
            )
            await mic.feed(8, VOICE)
            await _until(lambda: any(e["type"] == "input_audio_buffer.append" for e in peer1.sent))
            await mic.feed(35, SILENCE)
            await _until(lambda: peer1.closed >= 1)
            # Inject a late confirm_allow on the retired peer1; next turn must dial peer2 cleanly.
            peer1._emit_vad_completion({"reply": "confirm_allow\n"})
            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn is not None and agent.turn.done())
            assert dial.call_count == 2
            assert not client.commands

    asyncio.run(run())


def test_late_readonly_transcript_blocks_click_before_dispatch(monkeypatch):
    """S3: Even when transcription.completed arrives after speech_stopped, readonly intent still blocks clicks."""

    async def run():
        peer = _NativeVadPeer(
            vad_replies=[{"transcript": "只看屏幕，不要操作，解释一下", "reply": "click 500 500\ndone 解释完成\n"}],
            vad_trigger_audio_bytes=3200,
        )
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, _dial):
            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn is not None and agent.turn.done())
            assert not client.commands
            assert agent.stats["readonly_blocks"] >= 1

    asyncio.run(run())


@pytest.mark.parametrize("reject_transcription", [False, True])
def test_no_uploaded_frame_blocks_blind_click_and_triggers_observe(monkeypatch, reject_transcription):
    """S4: If no frame was actually uploaded to the model, blind coordinates must not execute."""

    async def run():
        peer = _NativeVadPeer(
            vad_replies=[
                {"reply": "click 500 500\n", "transcript": "" if reject_transcription else "请点击中间的按钮"}
            ],
            reject_transcription=reject_transcription,
            manual_replies=["done 看到新画面再执行\n"],
            vad_trigger_audio_bytes=3200,
        )
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, _dial):
            monkeypatch.setattr(agent.adapter, "push_native_vad_image", AsyncMock(return_value=False))
            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn is not None and agent.turn.done() and agent.stats["steps"] >= 2)
            assert not client.commands
            assert any(e["type"] == "response.create" for e in peer.sent)

    asyncio.run(run())


def test_privacy_frame_hold_stops_pending_image_and_audio_upload(monkeypatch):
    """S5: Enabling privacy frame_hold mid-turn must immediately halt queued image and audio uploads."""

    async def run():
        gate_encode = asyncio.Event()
        encode_started = asyncio.Event()
        peer = _NativeVadPeer(ignore_vad_audio=True)
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, _dial):
            orig_encode = agent.native_vad._encode_frame_for_wire

            async def slow_encode(frame):
                encode_started.set()
                await gate_encode.wait()
                return await orig_encode(frame)

            monkeypatch.setattr(agent.native_vad, "_encode_frame_for_wire", slow_encode)
            await mic.feed(10, VOICE)
            await encode_started.wait()
            await client.session.receive(json.dumps({"type": "client.state", "data": {"frames_held": "secure"}}))
            gate_encode.set()
            n_audio_before = sum(1 for e in peer.sent if e["type"] == "input_audio_buffer.append")
            await mic.feed(25, VOICE)
            await asyncio.sleep(0.03)
            assert not any(e["type"] == "input_image_buffer.append" for e in peer.sent)
            assert sum(1 for e in peer.sent if e["type"] == "input_audio_buffer.append") == n_audio_before

    asyncio.run(run())


def test_slow_handshake_does_not_misclassify_short_speech_as_noise(monkeypatch):
    """S9: Silence accumulated before handshake finishes must not trip unstarted_silence_ms and drop speech."""

    async def run():
        peer = _NativeVadPeer(
            vad_replies=[{"reply": "click 500 500\ndone 慢握手成功\n", "transcript": "请点击中间的按钮"}],
            vad_trigger_audio_bytes=3200,
        )
        created = peer.inbox.get_nowait()
        async with _native_live(monkeypatch, [peer], unstarted_silence_ms=600) as (agent, client, mic, dial):
            await mic.feed(15, VOICE)
            await _until(lambda: dial.called)
            # 40 silent frames = 800 ms > 600 ms while handshake is still pending.
            await mic.feed(40, SILENCE)
            assert agent.native_vad.current is not None
            assert not agent.native_vad.current.idle_abort_event.is_set()
            # Release handshake -> audio uploads cleanly and executes the click.
            peer.inbox.put_nowait(created)
            await _until(lambda: agent.turn is not None and agent.turn.done())
            assert client.commands == ["click 320 200"]

    asyncio.run(run())


def test_cold_dial_frames_do_not_upload_out_of_order(monkeypatch):
    """S11: Frames arriving during cold dial must not queue behind the initial frame and upload out of order."""

    async def run():
        fake_now = [10.0]
        peer = _NativeVadPeer(ignore_vad_audio=True)
        created = peer.inbox.get_nowait()
        async with _native_live(monkeypatch, [peer], frame_sync_interval_s=1.0, clock=lambda: fake_now[0]) as (
            agent,
            client,
            mic,
            dial,
        ):
            await mic.feed(10, VOICE)
            await _until(lambda: dial.called)
            client.frame(2)
            client.frame(3)
            peer.inbox.put_nowait(created)
            await _until(lambda: any(e["type"] == "input_image_buffer.append" for e in peer.sent))
            await asyncio.sleep(0.02)
            assert sum(1 for e in peer.sent if e["type"] == "input_image_buffer.append") == 1
            assert agent.native_vad.current is not None and agent.native_vad.current.raw_frame.seq == 3

    asyncio.run(run())


def test_handshake_rate_limit_does_not_downgrade_and_cache_renegotiates(monkeypatch):
    """S12: 429 must fail fast in 1 attempt, cached VAD still falls back on redial, and explicit null VAD rejects."""

    async def run():
        # 12a: 429 rate limit on hosted adapter sends only 1 session.update and raises GatewayRefusal.
        peer_429 = _NativeVadPeer()

        async def send_429(raw):
            ev = json.loads(raw)
            peer_429.sent.append(ev)
            if ev["type"] == "session.update":
                peer_429.inbox.put_nowait(
                    json.dumps(
                        {
                            "type": "error",
                            "error": {"code": "rate_limit_exceeded", "message": "429", "retry_after_s": "30"},
                        }
                    )
                )

        peer_429.send = send_429
        adapter = QwenRealtimeAdapter("offline", hosted_session="hosted-1")
        monkeypatch.setattr(qwen_realtime, "hosted_connect", AsyncMock(return_value=peer_429))
        monkeypatch.setattr(qwen_realtime.raixis_auth, "get_access_token", lambda **kw: "tok")
        monkeypatch.setattr(qwen_realtime.raixis_auth, "api_base", lambda *a: "https://gateway.invalid")
        monkeypatch.setattr(adapter, "_ensure_authorized", AsyncMock(return_value=None))
        with pytest.raises(qwen_realtime.GatewayRefusal) as exc_info:
            await adapter.open_native_vad("sys", vad_type="semantic_vad_ec", enable_transcription=True)
        assert exc_info.value.status_code == 429
        assert exc_info.value.retry_after_s == 30.0
        assert sum(1 for e in peer_429.sent if e["type"] == "session.update") == 1

        # 12b + 12c: First connect caches semantic_vad_ec; second connect returns explicit turn_detection=None
        # for semantic_vad_ec -> adapter falls back to semantic_vad instead of getting stuck on cached candidate.
        peer_ok = _NativeVadPeer()
        peer_null_ec = _NativeVadPeer()
        orig_send = peer_null_ec.send

        async def send_null_ec(raw):
            ev = json.loads(raw)
            if (
                ev["type"] == "session.update"
                and (ev["session"].get("turn_detection") or {}).get("type") == "semantic_vad_ec"
            ):
                peer_null_ec.sent.append(ev)
                peer_null_ec.inbox.put_nowait(
                    json.dumps({"type": "session.updated", "session": {"turn_detection": None}})
                )
                return
            await orig_send(raw)

        peer_null_ec.send = send_null_ec
        adapter2 = QwenRealtimeAdapter("offline")
        monkeypatch.setattr(qwen_realtime, "ws_connect", AsyncMock(side_effect=[peer_ok, peer_null_ec]))
        try:
            await adapter2.open_native_vad("sys", vad_type="semantic_vad_ec", enable_transcription=True)
            assert adapter2.active_vad_type == "semantic_vad_ec"
            await adapter2.retire_socket(abort=True, preserve_goal=True)
            await adapter2.open_native_vad("sys", vad_type="semantic_vad_ec", enable_transcription=True)
            assert adapter2.active_vad_type == "semantic_vad"
        finally:
            await adapter2.close()

    asyncio.run(run())


def test_text_turn_arms_idle_disconnect_in_native_vad_mode(monkeypatch):
    """S13: Completing a text turn in native VAD mode must still arm idle disconnect."""

    async def run():
        peer = _NativeVadPeer(manual_replies=["done 文字任务完成\n"])
        async with _native_live(monkeypatch, [peer], hot_tail_s=0.05) as (agent, _client, _mic, _dial):
            agent.native_vad.hot_tail_s = 0.04
            assert agent.submit_text("总结一下当前画面")
            await _until(lambda: agent.turn is not None and agent.turn.done() and not agent._busy)
            await _until(lambda: peer.closed >= 1)

    asyncio.run(run())


def test_flush_and_borderline_speaker_close_do_not_hang_when_server_silent(monkeypatch):
    """S14 + M3: Explicit flush() and speaker-lock local-close upload must time out cleanly instead of hanging."""

    async def run():
        # Part 1: Explicit flush() on silent server.
        peer1 = _NativeVadPeer(ignore_vad_audio=True)
        async with _native_live(monkeypatch, [peer1], unstarted_silence_ms=600) as (agent, _client, mic, _dial):
            agent.adapter.timeout_s = 0.05
            await mic.feed(8, VOICE)
            await _until(lambda: any(e["type"] == "input_audio_buffer.append" for e in peer1.sent))
            agent.flush_audio()
            await _until(lambda: peer1.closed >= 1 and agent.native_vad.current is None, timeout_s=2.0)

        # Part 2 (M3): Short utterance verified only when local AudioGate closes -> must pad + EOF + watchdog.
        peer2 = _NativeVadPeer(ignore_vad_audio=True)
        lock = make_lock(lambda _: OWNER, upload_policy="strict_zero_upload")
        async with _native_live(monkeypatch, [peer2], lock=lock, unstarted_silence_ms=600) as (
            agent,
            _client,
            mic,
            _dial,
        ):
            agent.adapter.timeout_s = 0.05
            # 20 frames (400 ms) < 1.0s mid-verify window, >= 300 ms final verify threshold.
            await mic.feed(20, VOICE)
            # Trigger local gate close (simulating 6s silence ceiling / local close without explicit flush).
            uid = agent.native_vad.gate.utterance_id
            agent.native_vad.gate.close_utterance()
            agent.native_vad.put("close", (uid, "silence", {}))
            await _until(lambda: any(e["type"] == "input_audio_buffer.append" for e in peer2.sent), timeout_s=2.0)
            await _until(lambda: peer2.closed >= 1 and agent.native_vad.current is None, timeout_s=2.0)

    asyncio.run(run())


def test_takeover_and_barge_in_preserve_voice_goal_across_reconnect(monkeypatch):
    """S10 + M5: Both takeover-then-'继续' and mid-task barge-in must carry the earlier voice goal to the new WS."""

    async def run():
        hold_step1 = asyncio.Event()
        peer1 = _NativeVadPeer(
            vad_replies=[{"transcript": "帮我把订单表导出成PDF", "reply": "click 500 500\n"}],
            manual_replies=["click 900 900\n"],
            hold_manual_event=hold_step1,
            vad_trigger_audio_bytes=3200,
        )
        peer2 = _NativeVadPeer(
            vad_replies=[{"transcript": "继续", "reply": "done 已继续导出\n"}],
            vad_trigger_audio_bytes=3200,
        )
        async with _native_live(monkeypatch, [peer1, peer2]) as (agent, client, mic, dial):
            await mic.feed(12, VOICE)
            await _until(lambda: any(e["type"] == "response.create" for e in peer1.sent))
            assert agent.adapter.has_pinned_voice_goal
            await agent.takeover("input")
            await _until(lambda: not agent._busy)
            assert agent._takeover_paused is True

            await mic.feed(12, VOICE)
            await _until(lambda: agent.stats["turns"] >= 2 and not agent._busy)
            assert dial.call_count == 2
            peer2_texts = [
                c.get("text", "")
                for e in peer2.sent
                if e["type"] == "conversation.item.create"
                for c in (e.get("item") or {}).get("content") or ()
            ]
            assert any("帮我把订单表导出成PDF" in t for t in peer2_texts)

    asyncio.run(run())


def test_stale_pre_confirm_turn_aborts_cleanly_without_concurrent_recv(monkeypatch):
    """M1: An expired pre-confirm native turn must stop its session_task and retire its socket before next confirm."""

    async def run():
        from freefall.live.qwen_direct import _PendingConfirm
        from freefall.stardive.dsl import ActionCommand

        peer1 = _NativeVadPeer(vad_replies=[{"reply": "done 旧响应\n"}], vad_trigger_audio_bytes=3200)
        # Keep peer1 open with a stalled response.done so session_task would stay in recv() if not aborted.
        orig_emit = peer1._emit_vad_completion

        def emit_without_done(spec):
            orig_emit(spec)
            items = []
            while not peer1.inbox.empty():
                items.append(peer1.inbox.get_nowait())
            for raw in items:
                if json.loads(raw).get("type") != "response.done":
                    peer1.inbox.put_nowait(raw)

        peer1._emit_vad_completion = emit_without_done
        peer2 = _NativeVadPeer(vad_replies=[{"reply": "confirm_deny\n"}], vad_trigger_audio_bytes=3200)
        async with _native_live(monkeypatch, [peer1, peer2]) as (agent, client, mic, dial):
            await mic.feed(12, VOICE)
            await _until(lambda: agent.native_vad._last_session_task is not None)
            first_task = agent.native_vad._last_session_task
            # Confirmation prompt appears AFTER the first utterance started.
            agent._pending_confirm = _PendingConfirm(
                token="tok-m1",
                summary="发送邮件",
                cmd=ActionCommand(verb="click", args={"x": 500, "y": 500}, raw="click 500 500"),
                line="click 320 200",
                mode="drive",
                sensitive_intent=True,
                goal_text="发送",
                created_at=1e12,
            )
            await _until(lambda: first_task.done() and peer1.closed >= 1, timeout_s=2.0)
            assert not client.commands

    asyncio.run(run())


def test_superseded_begin_drains_old_session_without_killing_new_socket(monkeypatch):
    """M2: Superseding an in-flight native turn must drain old session_task before starting the new turn."""

    async def run():
        peer1 = _NativeVadPeer(ignore_vad_audio=True)
        peer2 = _NativeVadPeer(
            vad_replies=[{"reply": "click 500 500\ndone 新轮成功\n", "transcript": "请点击中间的按钮"}],
            vad_trigger_audio_bytes=3200,
        )
        async with _native_live(monkeypatch, [peer1, peer2], unstarted_silence_ms=600) as (agent, client, mic, _dial):
            await mic.feed(8, VOICE)
            await _until(lambda: any(e["type"] == "input_audio_buffer.append" for e in peer1.sent))
            # Silence hits abort on peer1, then user immediately speaks a second utterance.
            await mic.feed(35, SILENCE)
            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn is not None and agent.turn.done() and not agent._busy)
            assert client.commands == ["click 320 200"]

    asyncio.run(run())


def test_pointer_cursor_sent_on_native_first_turn_and_not_fabricated(monkeypatch):
    """S15: Verified human pointer is sent as cursor=(x,y) on native first turn; absent pointer is not fabricated."""

    async def run():
        peer = _NativeVadPeer(vad_replies=[{"transcript": "点这里", "reply": "click 250 500\ndone ok\n"}])
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, _dial):
            client.session.capture_mode = "screen"
            client.session.displays = {
                7: {"id": 7, "origin": [-1600, 0], "width_pt": 1600, "height_pt": 800, "scale": 2}
            }
            client.frame(2)
            client.session.ring.newest().meta["display"] = 7
            client.session.pointer = {"x": -1200, "y": 400, "t": 1.0, "source": "human"}
            agent._verified_human_cursor_px = lambda frame: (int(frame.width * 0.25), int(frame.height * 0.5))

            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn is not None and agent.turn.done())
            sent_texts = [
                c.get("text", "")
                for e in peer.sent
                if e["type"] == "conversation.item.create"
                for c in (e.get("item") or {}).get("content") or ()
            ]
            assert any("cursor=(250,500)" in t for t in sent_texts)

    asyncio.run(run())


def test_ws_is_closed_handles_real_states_observed_wrapper_and_lightweight_fakes():
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from websockets.protocol import State

    assert qwen_realtime._ws_is_closed(None) is True
    assert qwen_realtime._ws_is_closed(_NativeVadPeer()) is False
    assert qwen_realtime._ws_is_closed(SimpleNamespace()) is False
    assert qwen_realtime._ws_is_closed(MagicMock()) is False
    assert qwen_realtime._ws_is_closed(AsyncMock()) is False
    assert qwen_realtime._ws_is_closed(SimpleNamespace(close_code=None, closed=0, state=State.OPEN)) is False
    assert qwen_realtime._ws_is_closed(SimpleNamespace(close_code=True)) is False
    assert qwen_realtime._ws_is_closed(SimpleNamespace(closed=1)) is False
    assert qwen_realtime._ws_is_closed(SimpleNamespace(state="UNCLOSED")) is False
    assert qwen_realtime._ws_is_closed(SimpleNamespace(close_code=4503)) is True
    assert qwen_realtime._ws_is_closed(SimpleNamespace(closed=True)) is True
    assert qwen_realtime._ws_is_closed(SimpleNamespace(state=State.CLOSING)) is True
    assert qwen_realtime._ws_is_closed(SimpleNamespace(state=State.CLOSED)) is True
    assert qwen_realtime._ws_is_closed(SimpleNamespace(state="CLOSED")) is True
    assert qwen_realtime._ws_is_closed(SimpleNamespace(state="State.CLOSED")) is True
    assert qwen_realtime._ws_is_closed(SimpleNamespace(transport=SimpleNamespace(is_closing=lambda: True))) is True
    assert qwen_realtime._ws_is_closed(SimpleNamespace(transport=SimpleNamespace(is_closing=lambda: False))) is False
    assert (
        qwen_realtime._ws_is_closed(
            SimpleNamespace(transport=SimpleNamespace(is_closing=lambda: (_ for _ in ()).throw(RuntimeError("boom"))))
        )
        is False
    )

    assert qwen_realtime._ws_close_code(None) is None
    assert qwen_realtime._ws_close_code(MagicMock()) is None
    assert qwen_realtime._ws_close_code(SimpleNamespace(close_code=True)) is None
    assert qwen_realtime._ws_close_code(SimpleNamespace(close_code=4503)) == 4503

    open_observed = qwen_realtime._ObservedSocket(SimpleNamespace(state=State.OPEN), 1, lambda *a: None)
    closed_observed = qwen_realtime._ObservedSocket(SimpleNamespace(close_code=4503), 2, lambda *a: None)
    assert qwen_realtime._ws_is_closed(open_observed) is False
    assert qwen_realtime._ws_is_closed(closed_observed) is True
    assert qwen_realtime._ws_close_code(closed_observed) == 4503


def test_open_native_vad_detects_idle_closed_4503_socket_and_redials_fresh(monkeypatch):
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close
    from websockets.protocol import State

    async def run():
        # Part 1: End-to-end idle close (close_code=4503) detected in open_native_vad -> redials cleanly.
        peer1 = _NativeVadPeer(
            vad_replies=[{"reply": "click 500 500\ndone 第一轮\n", "transcript": "请点击中间的按钮"}],
            vad_trigger_audio_bytes=3200,
        )
        peer2 = _NativeVadPeer(vad_replies=[{"reply": "done 第二轮成功\n"}], vad_trigger_audio_bytes=3200)
        async with _native_live(monkeypatch, [peer1, peer2]) as (agent, client, mic, dial):
            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn is not None and agent.turn.done() and agent.stats["turns"] == 1)
            assert dial.call_count == 1
            assert agent.adapter._ws is peer1

            assert client.commands == ["click 320 200"]
            # Upstream closes the idle warm socket with 4503 while quiet.
            peer1.close_code = 4503
            peer1.state = State.CLOSED

            await mic.feed(12, VOICE)
            await _until(lambda: agent.stats["turns"] == 2 and agent.turn is not None and agent.turn.done())
            assert dial.call_count == 2
            assert peer1.closed >= 1
            assert agent.adapter._ws is peer2
            assert any("第二轮成功" in ans for ans in client.answers)
            assert not any("暂不可用" in ans or "断开" in ans for ans in client.answers)

        # Part 2: clear_live_audio failure on prestreamed dead socket retires and redials fresh.
        dead_peer = _NativeVadPeer()
        fresh_peer = _NativeVadPeer()
        orig_send = dead_peer.send

        async def fail_on_clear(raw):
            ev = json.loads(raw)
            if ev.get("type") == "input_audio_buffer.clear":
                raise ConnectionClosedError(Close(4503, "dead"), None, None)
            await orig_send(raw)

        dead_peer.send = fail_on_clear
        adapter = QwenRealtimeAdapter("offline")
        monkeypatch.setattr(qwen_realtime, "ws_connect", AsyncMock(side_effect=[dead_peer, fresh_peer]))
        try:
            await adapter.open_native_vad("sys", vad_type="semantic_vad_ec", enable_transcription=True)
            assert adapter._ws is dead_peer
            adapter._prestreamed.extend(b"\x01" * 640)
            await adapter.open_native_vad("sys", vad_type="semantic_vad_ec", enable_transcription=True)
            assert adapter._ws is fresh_peer
            assert dead_peer.closed >= 1

            # Part 3: prepare_native_vad_turn refuses to write to an already-closed socket,
            # preserves close_code when present, and falls back to ConnectionError when absent.
            fresh_peer.close_code = 4503
            sent_before = len(fresh_peer.sent)
            with pytest.raises(ConnectionClosedError) as closed_exc:
                await adapter.prepare_native_vad_turn(
                    type("Ctx", (), {"step_count": 0, "compactions": 0, "retire_previous_items": False})()
                )
            assert closed_exc.value.rcvd is not None and closed_exc.value.rcvd.code == 4503
            assert adapter._ws is None
            assert len(fresh_peer.sent) == sent_before

            no_code_peer = _NativeVadPeer()
            no_code_peer.state = State.CLOSED
            adapter._ws = no_code_peer
            with pytest.raises(ConnectionError):
                await adapter.prepare_native_vad_turn(
                    type("Ctx", (), {"step_count": 0, "compactions": 0, "retire_previous_items": False})()
                )
            assert adapter._ws is None
            assert no_code_peer.closed >= 1
            assert not no_code_peer.sent
        finally:
            await adapter.close()

    asyncio.run(run())


def test_mid_prepare_4503_on_warm_socket_self_heals_via_single_retry(monkeypatch):
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    async def run():
        peer1 = _NativeVadPeer(vad_replies=[{"reply": "done 第一轮\n"}], vad_trigger_audio_bytes=3200)
        peer2 = _NativeVadPeer(
            vad_replies=[{"reply": "click 500 500\n", "transcript": "请点击中间的按钮"}],
            manual_replies=["done 暖连接自愈\n"],
            vad_trigger_audio_bytes=3200,
        )
        async with _native_live(monkeypatch, [peer1, peer2]) as (agent, client, mic, dial):
            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn is not None and agent.turn.done() and agent.stats["turns"] == 1)
            assert dial.call_count == 1
            assert agent.adapter._ws is peer1

            # Warm socket has no close_code yet, so open_native_vad reuses it, then prepare hits 4503.
            async def dead_send(raw):
                raise ConnectionClosedError(Close(4503, "upstream idle close"), None, None)

            peer1.send = dead_send

            begin_calls = 0
            orig_begin_voice = agent.context.begin_voice

            def tracked_begin_voice(*, continuing: bool) -> None:
                nonlocal begin_calls
                begin_calls += 1
                orig_begin_voice(continuing=continuing)

            monkeypatch.setattr(agent.context, "begin_voice", tracked_begin_voice)

            await mic.feed(12, VOICE)
            await _until(lambda: agent.stats["turns"] == 2 and agent.turn is not None and agent.turn.done())
            assert dial.call_count == 2
            assert peer1.closed >= 1
            assert agent.adapter._ws is peer2
            assert begin_calls == 1
            assert client.commands == ["click 320 200"]
            assert any("暖连接自愈" in ans for ans in client.answers)
            assert not any("暂不可用" in ans or "断开" in ans for ans in client.answers)

    asyncio.run(run())


def test_fresh_socket_failure_retires_adapter_ws_so_next_turn_redials(monkeypatch):
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    async def run():
        peer1 = _NativeVadPeer(vad_trigger_audio_bytes=3200)
        orig_send = peer1.send

        async def fail_after_handshake(raw):
            ev = json.loads(raw)
            if ev.get("type") in ("conversation.item.create", "conversation.item.delete"):
                raise ConnectionClosedError(Close(4503, "fresh drop"), None, None)
            await orig_send(raw)

        peer1.send = fail_after_handshake
        peer2 = _NativeVadPeer(vad_replies=[{"reply": "done 下一轮正常\n"}], vad_trigger_audio_bytes=3200)
        async with _native_live(monkeypatch, [peer1, peer2]) as (agent, client, mic, dial):
            # Ensure prepare_native_vad_turn sends a preamble item on the fresh socket.
            # Feed 6 frames (120ms) so a fast failure + local gate close cannot trigger a 2nd onset in the same feed.
            agent._voice_question = "请确认"
            await mic.feed(6, VOICE)
            await _until(
                lambda: agent.native_vad._last_session_task is not None and agent.native_vad._last_session_task.done()
            )
            # Fresh socket must NOT retry immediately, AND must retire adapter._ws so it never loops.
            assert dial.call_count == 1
            assert agent.adapter._ws is None
            assert peer1.closed >= 1
            assert len(client.answers) == 1

            # Next turn dials fresh peer2 and succeeds cleanly.
            agent._voice_question = ""
            await mic.feed(12, VOICE)
            await _until(lambda: agent.stats["turns"] == 1 and agent.turn is not None and agent.turn.done())
            assert dial.call_count == 2
            assert agent.adapter._ws is peer2
            assert any("下一轮正常" in ans for ans in client.answers)

    asyncio.run(run())


def test_session_except_retires_socket_even_when_prepare_does_not(monkeypatch):
    """Defense-in-depth: _run_native_vad_session must retire adapter._ws even if prepare raises without retiring."""

    async def run():
        peer1 = _NativeVadPeer()
        peer2 = _NativeVadPeer(vad_replies=[{"reply": "done 恢复\n"}], vad_trigger_audio_bytes=3200)
        async with _native_live(monkeypatch, [peer1, peer2]) as (agent, client, mic, dial):
            orig_prepare = agent.adapter.prepare_native_vad_turn
            failed_once = False

            async def failing_prepare(*args, **kwargs):
                nonlocal failed_once
                if not failed_once:
                    failed_once = True
                    raise RuntimeError("boom_without_retire")
                return await orig_prepare(*args, **kwargs)

            monkeypatch.setattr(agent.adapter, "prepare_native_vad_turn", failing_prepare)
            await mic.feed(6, VOICE)
            await _until(
                lambda: agent.native_vad._last_session_task is not None and agent.native_vad._last_session_task.done()
            )
            assert dial.call_count == 1
            assert agent.adapter._ws is None
            assert peer1.closed >= 1

            await mic.feed(12, VOICE)
            await _until(lambda: agent.stats["turns"] == 1 and agent.turn is not None and agent.turn.done())
            assert dial.call_count == 2
            assert any("恢复" in ans for ans in client.answers)

    asyncio.run(run())


def test_repeated_nonfatal_errors_throttle_ui_reply(monkeypatch):
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    async def run():
        fake_now = [100.0]

        def make_dropping_peer() -> _NativeVadPeer:
            p = _NativeVadPeer()
            orig = p.send

            async def send_drop(raw):
                ev = json.loads(raw)
                if ev.get("type") == "conversation.item.create":
                    raise ConnectionClosedError(Close(4503, "storm"), None, None)
                await orig(raw)

            p.send = send_drop
            return p

        peers = [make_dropping_peer(), make_dropping_peer(), make_dropping_peer()]
        async with _native_live(monkeypatch, peers, clock=lambda: fake_now[0]) as (agent, client, mic, dial):
            agent._voice_question = "触发prepare"

            # Failure 1 at t=100.0 -> emits UI reply.
            await mic.feed(6, VOICE)
            await _until(
                lambda: agent.native_vad._last_session_task is not None and agent.native_vad._last_session_task.done()
            )
            assert dial.call_count == 1
            assert agent.adapter._ws is None
            assert len(client.answers) == 1

            # Failure 2 at t=103.0 (< 10.0s cooldown) -> throttled, no duplicate UI reply.
            fake_now[0] = 103.0
            await mic.feed(6, VOICE)
            await _until(lambda: dial.call_count == 2 and agent.native_vad._last_session_task.done())
            assert agent.adapter._ws is None
            assert len(client.answers) == 1

            # Failure 3 at t=110.5 (>= 10.0s cooldown) -> emits UI reply again.
            fake_now[0] = 110.5
            await mic.feed(6, VOICE)
            await _until(lambda: dial.call_count == 3 and agent.native_vad._last_session_task.done())
            assert agent.adapter._ws is None
            assert len(client.answers) == 2

    asyncio.run(run())


@pytest.mark.parametrize(
    "ws_code,hint,expect_disconnect",
    [
        (4401, "登录", True),
        (4402, "积分", True),
        (4403, "开通", True),
        (4422, "安全审核", True),
        (4429, "过多", False),
    ],
)
def test_fatal_hosted_errors_bypass_throttle_never_retry_warm_and_disconnect_immediately(
    monkeypatch, ws_code, hint, expect_disconnect
):
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    async def run():
        fake_now = [100.0]
        peer1 = _NativeVadPeer(vad_replies=[{"reply": "done 首轮成功\n"}], vad_trigger_audio_bytes=3200)
        dial = AsyncMock(side_effect=[peer1])
        monkeypatch.setattr(qwen_realtime, "hosted_connect", dial)
        monkeypatch.setattr(qwen_realtime.raixis_auth, "get_access_token", lambda **kw: "tok")
        monkeypatch.setattr(qwen_realtime.raixis_auth, "api_base", lambda *a: "https://gateway.invalid")
        monkeypatch.setattr(
            local_speech,
            "LocalTranscription",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("local SenseVoice must not run")),
        )

        client = _RecordingClient("success")
        mic_holder: list[_MicFeeder | None] = [None]
        gate = AudioGate(
            SileroDetector(probability=lambda pcm: 1.0 if any(pcm) else 0.0),
            clock=lambda: mic_holder[0].now if mic_holder[0] else 0.0,
        )
        adapter = QwenRealtimeAdapter("offline", hosted_session="hosted-1", max_hot_ws_turns=4)
        monkeypatch.setattr(adapter, "_ensure_authorized", AsyncMock(return_value=None))
        agent = client.session.live = QwenDirectLiveAgent(
            client.session,
            adapter=adapter,
            db_path=":memory:",
            audio_gate=gate,
            stream_audio_live=True,
            heartbeat_s=0.1,
            native_vad="semantic_vad_ec",
        )
        agent._hosted = True
        agent.native_vad.clock = lambda: fake_now[0]
        mic = _MicFeeder(agent)
        mic_holder[0] = mic
        await agent.start()
        client.frame(1)
        try:
            # Turn 1 succeeds and establishes warm connected socket.
            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn is not None and agent.turn.done() and agent.stats["turns"] == 1)
            assert agent.native_vad.connected is True
            assert adapter._ws is peer1
            answers_after_t1 = len(client.answers)

            # Populate cached auth and pretend a non-fatal error reply was JUST emitted 0.5s ago.
            adapter._authorization = "Bearer secret"
            agent.native_vad._last_nonfatal_error_reply_at = 100.0
            fake_now[0] = 100.5

            # Warm socket now fails during prepare with fatal/refusal hosted close code.
            async def fatal_send(_raw):
                raise ConnectionClosedError(Close(ws_code, "fatal"), None, None)

            peer1.send = fatal_send

            await mic.feed(6, VOICE)
            await _until(
                lambda: agent.native_vad._last_session_task is not None and agent.native_vad._last_session_task.done()
            )
            if agent.native_vad.disconnect is not None:
                await asyncio.wait_for(agent.native_vad.disconnect, 2.0)

            # Must NOT retry warm socket, must retire socket, must emit immediately despite cooldown.
            assert dial.call_count == 1
            assert adapter._ws is None
            assert peer1.closed >= 1
            if ws_code in (4401, 4403):
                assert adapter._authorization is None
            else:
                assert adapter._authorization == "Bearer secret"
            assert len(client.answers) == answers_after_t1 + 1
            assert hint in client.answers[-1]
            if expect_disconnect:
                assert client.session.live is None
                assert client.states and client.states[-1]["on"] is False
            else:
                assert client.session.live is agent
        finally:
            await agent.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "ws_code,hint,expect_disconnect",
    [
        (4401, "登录", True),
        (4402, "积分", True),
        (4403, "开通", True),
        (4422, "安全审核", True),
        (4429, "过多", False),
    ],
)
def test_prepare_entry_preserves_hosted_close_codes_without_warm_retry(monkeypatch, ws_code, hint, expect_disconnect):
    async def run():
        fake_now = [100.0]
        peer1 = _NativeVadPeer(vad_replies=[{"reply": "done 首轮成功\n"}], vad_trigger_audio_bytes=3200)
        dial = AsyncMock(side_effect=[peer1])
        monkeypatch.setattr(qwen_realtime, "hosted_connect", dial)
        monkeypatch.setattr(qwen_realtime.raixis_auth, "get_access_token", lambda **kw: "tok")
        monkeypatch.setattr(qwen_realtime.raixis_auth, "api_base", lambda *a: "https://gateway.invalid")
        monkeypatch.setattr(
            local_speech,
            "LocalTranscription",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("local SenseVoice must not run")),
        )

        client = _RecordingClient("success")
        mic_holder: list[_MicFeeder | None] = [None]
        gate = AudioGate(
            SileroDetector(probability=lambda pcm: 1.0 if any(pcm) else 0.0),
            clock=lambda: mic_holder[0].now if mic_holder[0] else 0.0,
        )
        adapter = QwenRealtimeAdapter("offline", hosted_session="hosted-1", max_hot_ws_turns=4)
        monkeypatch.setattr(adapter, "_ensure_authorized", AsyncMock(return_value=None))
        agent = client.session.live = QwenDirectLiveAgent(
            client.session,
            adapter=adapter,
            db_path=":memory:",
            audio_gate=gate,
            stream_audio_live=True,
            heartbeat_s=0.1,
            native_vad="semantic_vad_ec",
        )
        agent._hosted = True
        agent.native_vad.clock = lambda: fake_now[0]
        mic = _MicFeeder(agent)
        mic_holder[0] = mic
        await agent.start()
        client.frame(1)
        try:
            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn is not None and agent.turn.done() and agent.stats["turns"] == 1)
            assert adapter._ws is peer1
            answers_after_t1 = len(client.answers)
            sent_after_t1 = len(peer1.sent)

            # Simulate close_code arriving right after open_native_vad reused the warm socket.
            adapter._authorization = "Bearer secret"
            agent.native_vad._last_nonfatal_error_reply_at = 100.0
            fake_now[0] = 100.5
            orig_open = adapter.open_native_vad

            async def open_then_close(*args, **kwargs):
                await orig_open(*args, **kwargs)
                peer1.close_code = ws_code

            monkeypatch.setattr(adapter, "open_native_vad", open_then_close)

            await mic.feed(6, VOICE)
            await _until(
                lambda: agent.native_vad._last_session_task is not None and agent.native_vad._last_session_task.done()
            )
            if agent.native_vad.disconnect is not None:
                await asyncio.wait_for(agent.native_vad.disconnect, 2.0)

            assert dial.call_count == 1
            assert len(peer1.sent) == sent_after_t1
            assert adapter._ws is None
            assert peer1.closed >= 1
            if ws_code in (4401, 4403):
                assert adapter._authorization is None
            else:
                assert adapter._authorization == "Bearer secret"
            assert len(client.answers) == answers_after_t1 + 1
            assert hint in client.answers[-1]
            if expect_disconnect:
                assert client.session.live is None
                assert client.states and client.states[-1]["on"] is False
            else:
                assert client.session.live is agent
        finally:
            await agent.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "ws_code,expected_exc_type",
    [
        (4401, "ConnectionClosedError"),
        (4402, "GatewayRefusal"),
        (4403, "ConnectionClosedError"),
        (4422, "ConnectionClosedError"),
        (4429, "GatewayRefusal"),
    ],
)
def test_open_native_vad_clear_live_audio_hosted_fatal_or_refusal_does_not_redial(
    monkeypatch, ws_code, expected_exc_type
):
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    async def run():
        peer1 = _NativeVadPeer()
        peer2 = _NativeVadPeer()
        orig_send = peer1.send

        async def fail_clear(raw):
            ev = json.loads(raw)
            if ev.get("type") == "input_audio_buffer.clear":
                raise ConnectionClosedError(Close(ws_code, "hosted"), None, None)
            await orig_send(raw)

        peer1.send = fail_clear
        dial = AsyncMock(side_effect=[peer1, peer2])
        adapter = QwenRealtimeAdapter("offline", hosted_session="hosted-1")
        monkeypatch.setattr(qwen_realtime, "hosted_connect", dial)
        monkeypatch.setattr(qwen_realtime.raixis_auth, "get_access_token", lambda **kw: "tok")
        monkeypatch.setattr(qwen_realtime.raixis_auth, "api_base", lambda *a: "https://gateway.invalid")
        monkeypatch.setattr(adapter, "_ensure_authorized", AsyncMock(return_value=None))
        try:
            await adapter.open_native_vad("sys", vad_type="semantic_vad_ec", enable_transcription=True)
            assert dial.call_count == 1
            adapter._authorization = "Bearer secret"
            adapter._prestreamed.extend(b"\x01" * 640)

            exc_cls = qwen_realtime.GatewayRefusal if expected_exc_type == "GatewayRefusal" else ConnectionClosedError
            with pytest.raises(exc_cls):
                await adapter.open_native_vad("sys", vad_type="semantic_vad_ec", enable_transcription=True)

            assert dial.call_count == 1
            assert adapter._ws is None
            assert peer1.closed >= 1
            if ws_code in (4401, 4403):
                assert adapter._authorization is None
            else:
                assert adapter._authorization == "Bearer secret"
        finally:
            await adapter.close()

    asyncio.run(run())


def test_open_native_vad_clear_live_audio_cancelled_retires_without_preserving_goal(monkeypatch):
    async def run():
        peer = _NativeVadPeer()
        orig_send = peer.send

        async def cancel_on_clear(raw):
            ev = json.loads(raw)
            if ev.get("type") == "input_audio_buffer.clear":
                raise asyncio.CancelledError
            await orig_send(raw)

        peer.send = cancel_on_clear
        adapter = QwenRealtimeAdapter("offline")
        monkeypatch.setattr(qwen_realtime, "ws_connect", AsyncMock(side_effect=[peer]))
        try:
            await adapter.open_native_vad("sys", vad_type="semantic_vad_ec", enable_transcription=True)
            adapter._active_voice_goal = "旧任务"
            adapter._pinned_voice_transcript = "旧任务"
            adapter._prestreamed.extend(b"\x01" * 640)
            with pytest.raises(asyncio.CancelledError):
                await adapter.open_native_vad("sys", vad_type="semantic_vad_ec", enable_transcription=True)
            assert adapter._ws is None
            assert peer.closed >= 1
            assert adapter._recovery_allowed is False
            assert adapter._active_voice_goal == ""
            assert adapter._pinned_voice_transcript == ""
        finally:
            await adapter.close()

    asyncio.run(run())


def test_warm_retry_double_failure_is_bounded_and_retires_second_socket(monkeypatch):
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    async def run():
        peer1 = _NativeVadPeer(vad_replies=[{"reply": "done 第一轮\n"}], vad_trigger_audio_bytes=3200)
        peer2 = _NativeVadPeer(vad_trigger_audio_bytes=3200)
        orig_p2_send = peer2.send

        async def p2_fail_prepare(raw):
            ev = json.loads(raw)
            if ev.get("type") in ("conversation.item.create", "conversation.item.delete"):
                raise ConnectionClosedError(Close(4503, "retry socket also dropped"), None, None)
            await orig_p2_send(raw)

        peer2.send = p2_fail_prepare
        peer3 = _NativeVadPeer(vad_replies=[{"reply": "done 不应拨号\n"}], vad_trigger_audio_bytes=3200)

        async with _native_live(monkeypatch, [peer1, peer2, peer3]) as (agent, client, mic, dial):
            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn is not None and agent.turn.done() and agent.stats["turns"] == 1)
            assert dial.call_count == 1
            answers_after_t1 = len(client.answers)

            async def p1_dead_send(_raw):
                raise ConnectionClosedError(Close(4503, "warm dropped"), None, None)

            peer1.send = p1_dead_send
            agent._voice_question = "确保重试prepare发包"

            begin_calls = 0
            orig_begin_voice = agent.context.begin_voice

            def tracked_begin_voice(*, continuing: bool) -> None:
                nonlocal begin_calls
                begin_calls += 1
                orig_begin_voice(continuing=continuing)

            monkeypatch.setattr(agent.context, "begin_voice", tracked_begin_voice)

            await mic.feed(6, VOICE)
            await _until(lambda: dial.call_count == 2 and agent.native_vad._last_session_task.done())

            # Strictly bounded to 1 retry (peer1 -> peer2, never peer3), and both failed sockets retired.
            assert dial.call_count == 2
            assert begin_calls == 1
            assert peer1.closed >= 1
            assert peer2.closed >= 1
            assert agent.adapter._ws is None
            assert len(client.answers) == answers_after_t1 + 1

    asyncio.run(run())


def test_prepare_native_vad_turn_cancelled_retires_with_preserve_goal_false(monkeypatch):
    async def run():
        peer = _NativeVadPeer()
        orig_send = peer.send

        async def cancel_on_create(raw):
            ev = json.loads(raw)
            if ev.get("type") == "conversation.item.create":
                raise asyncio.CancelledError
            await orig_send(raw)

        peer.send = cancel_on_create
        adapter = QwenRealtimeAdapter("offline")
        monkeypatch.setattr(qwen_realtime, "ws_connect", AsyncMock(side_effect=[peer]))
        try:
            await adapter.open_native_vad("sys", vad_type="semantic_vad_ec", enable_transcription=True)
            adapter._active_voice_goal = "导出报表"
            adapter._pinned_voice_transcript = "导出报表"
            adapter._recovery_allowed = True
            ctx = type("Ctx", (), {"step_count": 1, "compactions": 0, "retire_previous_items": False})()
            with pytest.raises(asyncio.CancelledError):
                await adapter.prepare_native_vad_turn(ctx, steering=True, extra_text="继续导出")
            assert adapter._ws is None
            assert peer.closed >= 1
            assert adapter._recovery_allowed is False
            assert adapter._active_voice_goal == ""
            assert adapter._pinned_voice_transcript == ""
        finally:
            await adapter.close()

    asyncio.run(run())


def test_error_cooldown_near_zero_reset_on_recovery_and_raw_4429_bypass(monkeypatch):
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    async def run():
        fake_now = [0.5]

        def make_dropping_peer(code: int = 4503) -> _NativeVadPeer:
            p = _NativeVadPeer()
            orig = p.send

            async def send_drop(raw):
                ev = json.loads(raw)
                if ev.get("type") == "conversation.item.create":
                    raise ConnectionClosedError(Close(code, "drop"), None, None)
                await orig(raw)

            p.send = send_drop
            return p

        noise_peer = _NativeVadPeer(ignore_vad_audio=True)
        ok_peer = _NativeVadPeer(vad_replies=[{"reply": "done 恢复成功\n"}], vad_trigger_audio_bytes=3200)
        peers = [
            make_dropping_peer(4503),
            make_dropping_peer(4503),
            noise_peer,
            make_dropping_peer(4503),
            make_dropping_peer(4429),
            ok_peer,
            make_dropping_peer(4503),
        ]
        async with _native_live(monkeypatch, peers, unstarted_silence_ms=600, clock=lambda: fake_now[0]) as (
            agent,
            client,
            mic,
            dial,
        ):
            agent._voice_question = "触发prepare"

            # 1) Clock near 0.0 (t=0.5): first non-fatal error MUST emit UI reply.
            await mic.feed(6, VOICE)
            await _until(lambda: dial.call_count == 1 and agent.native_vad._last_session_task.done())
            assert len(client.answers) == 1

            # 2) t=2.0 (< 10s cooldown): second non-fatal error is throttled.
            fake_now[0] = 2.0
            await mic.feed(6, VOICE)
            await _until(lambda: dial.call_count == 2 and agent.native_vad._last_session_task.done())
            assert len(client.answers) == 1

            # 3) t=3.0: noise-filtered turn (native_vad_idle_filtered) must NOT reset cooldown.
            fake_now[0] = 3.0
            agent._voice_question = ""
            await mic.feed(8, VOICE)
            await _until(
                lambda: dial.call_count == 3 and any(e["type"] == "input_audio_buffer.append" for e in noise_peer.sent)
            )
            await mic.feed(35, SILENCE)
            await _until(lambda: noise_peer.closed >= 1 and agent.native_vad._last_session_task.done())

            fake_now[0] = 4.0
            agent._voice_question = "触发prepare"
            await mic.feed(6, VOICE)
            await _until(lambda: dial.call_count == 4 and agent.native_vad._last_session_task.done())
            assert len(client.answers) == 1

            # 4) t=4.5: raw ConnectionClosed(4429) in direct mode bypasses throttle immediately.
            fake_now[0] = 4.5
            await mic.feed(6, VOICE)
            await _until(lambda: dial.call_count == 5 and agent.native_vad._last_session_task.done())
            assert len(client.answers) == 2
            assert "频繁" in client.answers[-1]

            # 5) t=5.0: recovered turn with real model raw_text resets the non-fatal cooldown.
            fake_now[0] = 5.0
            agent._voice_question = ""
            await mic.feed(12, VOICE)
            await _until(lambda: dial.call_count == 6 and agent.stats["turns"] == 1 and agent.turn.done())
            assert any("恢复成功" in ans for ans in client.answers)
            answers_after_recovery = len(client.answers)

            # 6) t=6.0 (only 1s after recovery and < 10s since t=0.5): next non-fatal error emits immediately.
            await agent.adapter.retire_socket(abort=True, preserve_goal=True)
            fake_now[0] = 6.0
            agent._voice_question = "触发prepare"
            await mic.feed(6, VOICE)
            await _until(lambda: dial.call_count == 7 and agent.native_vad._last_session_task.done())
            assert len(client.answers) == answers_after_recovery + 1

    asyncio.run(run())


def test_close_during_open_native_vad_retires_newly_opened_socket(monkeypatch):
    async def run():
        peer = _NativeVadPeer()
        open_entered = asyncio.Event()
        release_open = asyncio.Event()
        async with _native_live(monkeypatch, [peer]) as (agent, _client, mic, dial):
            orig_open = agent.adapter.open_native_vad

            async def slow_open(*args, **kwargs):
                open_entered.set()
                await release_open.wait()
                await orig_open(*args, **kwargs)

            monkeypatch.setattr(agent.adapter, "open_native_vad", slow_open)
            await mic.feed(6, VOICE)
            await open_entered.wait()
            session_task = agent.native_vad._last_session_task
            assert session_task is not None

            # Mark duplex closed while open_native_vad is mid-flight, then allow open to finish.
            agent.native_vad._closed = True
            release_open.set()
            await asyncio.wait_for(session_task, 2.0)

            assert dial.call_count == 1
            assert agent.adapter._ws is None
            assert peer.closed >= 1

    asyncio.run(run())


def test_frame_held_reject_cooldown_suppresses_repeated_spam_and_recovers_promptly(monkeypatch):
    """Sustained frames_held must notify once per cooldown window while keeping AudioGate closed for fast recovery."""

    async def run():
        now = [100.0]
        peer = _NativeVadPeer(
            vad_replies=[{"transcript": "点击这里", "reply": "click 500 500\ndone ok\n"}],
            vad_trigger_audio_bytes=3200,
        )
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, _dial):
            agent.native_vad.clock = lambda: now[0]
            await client.session.receive(json.dumps({"type": "client.state", "data": {"frames_held": "password"}}))

            # Continuous 800 ms speech during the same frames_held generation:
            # AudioGate re-opens every ~100 ms after close_utterance(), yet user must only see 1 pause notice.
            for _ in range(40):
                now[0] += 0.02
                await mic.feed(1, VOICE)
                await asyncio.sleep(0.002)
            await _until(lambda: len(client.answers) >= 1)
            await asyncio.sleep(0.03)
            assert len(client.answers) == 1
            assert "屏幕共享已暂停" in client.answers[0]
            assert not any(e["type"] == "input_audio_buffer.append" for e in peer.sent)
            # Local gate MUST stay closed (close_utterance preserved) so recovery has zero 6 s blind window.
            assert agent.native_vad.gate.state == "closed"

            # Recover screen sharing only 0.2 s later (far shorter than 6 s NATIVE_VAD_GATE_SILENCE_MS):
            # next spoken command must immediately open, upload, and execute.
            now[0] += 0.2
            await client.session.receive(json.dumps({"type": "client.state", "data": {}}))
            client.frame(2)
            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn is not None and agent.turn.done() and not agent._busy)
            assert client.commands == ["click 320 200"]

            # Entering a NEW hold generation 0.5 s later (< 5 s cooldown) must notify immediately once again.
            now[0] += 0.5
            await client.session.receive(json.dumps({"type": "client.state", "data": {"frames_held": "password"}}))
            answers_before = len(client.answers)
            for _ in range(15):
                now[0] += 0.02
                await mic.feed(1, VOICE)
                await asyncio.sleep(0.002)
            await _until(lambda: len(client.answers) == answers_before + 1)
            await asyncio.sleep(0.03)
            assert len(client.answers) == answers_before + 1

            # Staying in the SAME hold past cooldown (>= 5 s) gently notifies once more, then stays quiet.
            now[0] += 5.1
            for _ in range(15):
                now[0] += 0.02
                await mic.feed(1, VOICE)
                await asyncio.sleep(0.002)
            await _until(lambda: len(client.answers) == answers_before + 2)
            await asyncio.sleep(0.03)
            assert len(client.answers) == answers_before + 2

    asyncio.run(run())


def test_local_speech_is_loaded_nonblocking_and_filler_transcript_expansion(monkeypatch):
    from types import SimpleNamespace

    from freefall.stardive.audio import is_filler_transcript

    # 1. `local_speech.is_loaded` reflects `_model` without blocking on `_lock`.
    monkeypatch.setattr(local_speech, "_model", None)
    assert local_speech.is_loaded() is False
    assert local_speech.is_loaded(local_speech.BUNDLED_DEFAULT) is False

    fake_bundled = SimpleNamespace(spec=local_speech.BUNDLED_DEFAULT)
    monkeypatch.setattr(local_speech, "_model", fake_bundled)
    with local_speech._lock:
        assert local_speech.is_loaded() is True
        assert local_speech.is_loaded(local_speech.BUNDLED_DEFAULT) is True
        assert local_speech.is_loaded("qwen3-asr:1.7b") is False

    fake_other = SimpleNamespace(spec="qwen3-asr:1.7b")
    monkeypatch.setattr(local_speech, "_model", fake_other)
    assert local_speech.is_loaded() is False
    assert local_speech.is_loaded("qwen3-asr:1.7b") is True

    # 2. Expanded filler transcripts catch repeated fillers/laughs/coughs while preserving real commands.
    for filler in ("", "，。", "嗯", "嗯，", "嗯嗯嗯", "哈哈", "哈哈哈", "哎呀", "咳咳", "哦哦", "对对", "对，对"):
        assert is_filler_transcript(filler) is True, f"expected filler: {filler!r}"
    for real_cmd in ("停", "好", "不", "发", "确认", "对", "不要", "取消", "请停一下", "不对，点上面那个"):
        assert is_filler_transcript(real_cmd) is False, f"expected non-filler: {real_cmd!r}"


def test_busy_probe_enabled_checks_runtime_available_and_preload_busy_probe(monkeypatch):
    async def run():
        peer = _NativeVadPeer()
        async with _native_live(monkeypatch, [peer]) as (agent, _client, _mic, _dial):
            nv = agent.native_vad
            assert nv is not None
            preloaded: list[str] = []
            monkeypatch.setattr(local_speech, "_model", None)
            monkeypatch.setattr(local_speech, "preload", lambda spec, **kw: preloaded.append(spec))
            monkeypatch.setattr(local_speech, "is_bundled", lambda spec: True)
            monkeypatch.setattr(local_speech, "runtime_available", lambda spec: False)

            # Bundled files present, but runtime unavailable -> busy probe disabled & no preload.
            assert nv._busy_probe_enabled() is False
            nv.preload_busy_probe()
            assert preloaded == []

            # Both bundled + runtime available -> enabled and preload warms BUNDLED_DEFAULT once.
            monkeypatch.setattr(local_speech, "runtime_available", lambda spec: True)
            assert nv._busy_probe_enabled() is True
            nv.preload_busy_probe()
            assert preloaded == [local_speech.BUNDLED_DEFAULT]

            # Injected test transcriber always enables busy probe even if runtime_available is False,
            # and preload_busy_probe skips loading the real local model.
            monkeypatch.setattr(local_speech, "runtime_available", lambda spec: False)
            nv._busy_probe_transcriber = AsyncMock(return_value="嗯")
            assert nv._busy_probe_enabled() is True
            nv.preload_busy_probe()
            assert preloaded == [local_speech.BUNDLED_DEFAULT]

    asyncio.run(run())


def test_idle_farfield_filtering_defers_recovers_soft_onset_discards_chatter_and_honors_flush(monkeypatch):
    """Idle far-field filtering (default `auto` 0.40x owner baseline):
    - Normal near-field speech has zero added latency.
    - Far-field speech (< 0.40 * owner_rms) defers WS upload while keeping `pcm_buf`,
      and silently discards after 360 ms silence or 800 ms low-volume chatter (0 WS / 0 UI).
    - Soft-onset owner speech whose volume subsequently rises uploads the full lossless `pcm_buf`.
    - Explicit manual `flush_audio()` and pending confirmations bypass idle far-field filtering."""
    from freefall.live.qwen_direct import _PendingConfirm
    from freefall.stardive.dsl import ActionCommand

    FARFIELD = _tone(500)  # RMS ~353.5 (< 0.40 * VOICE ~848.5)

    async def run():
        peer = _NativeVadPeer(
            vad_replies=[
                {"transcript": "点击中间", "reply": "click 500 500\ndone 首轮校准完成\n"},
                {"transcript": "轻声起音指令", "reply": "done 轻声起音已完整收到\n"},
                {"transcript": "手动松手低声指令", "reply": "done 手动松手已收到\n"},
                {"transcript": "好", "reply": "confirm_deny\n"},
            ],
            vad_trigger_audio_bytes=3200,
        )
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, dial):
            # Turn 1: Cold-start owner near-field speech calibrates `_owner_speech_rms_p50`.
            await mic.feed(12, VOICE)
            await _until(lambda: agent.stats["turns"] == 1 and agent.turn is not None and agent.turn.done())
            assert dial.call_count == 1
            assert agent.native_vad._owner_speech_rms_p50 > 1500.0
            audio_appends_after_t1 = sum(1 for e in peer.sent if e["type"] == "input_audio_buffer.append")
            answers_after_t1 = len(client.answers)

            # Part A: Idle far-field burst followed by >= 360 ms silence -> deferred then silently discarded!
            await mic.feed(10, FARFIELD)
            assert agent.native_vad.current is not None
            assert agent.native_vad.current.upload_started is False
            assert sum(1 for e in peer.sent if e["type"] == "input_audio_buffer.append") == audio_appends_after_t1
            await mic.feed(20, SILENCE)  # 400 ms >= 360 ms
            await _until(lambda: agent.native_vad.idle_farfield_filtered == 1 and agent.native_vad.current is None)
            assert agent.native_vad.gate.state == "closed"
            assert agent.stats["turns"] == 1
            assert agent.stats["idle_farfield_filtered"] == 1
            assert sum(1 for e in peer.sent if e["type"] == "input_audio_buffer.append") == audio_appends_after_t1
            assert len(client.answers) == answers_after_t1

            # Part B: Sustained low-volume far-field chatter >= 800 ms -> silently discarded at 800 ms!
            await mic.feed(42, FARFIELD)  # 840 ms >= 800 ms
            await _until(lambda: agent.native_vad.idle_farfield_filtered == 2)
            await mic.feed(20, SILENCE)
            assert agent.stats["turns"] == 1
            assert sum(1 for e in peer.sent if e["type"] == "input_audio_buffer.append") == audio_appends_after_t1
            assert len(client.answers) == answers_after_t1

            # Part C: Soft-onset owner speech (10 frames FARFIELD, then 8 frames VOICE) ->
            # deferred during soft onset, then uploads full lossless `pcm_buf` immediately on volume rise!
            peer._vad_triggered = False
            await mic.feed(10, FARFIELD)
            assert agent.native_vad.current is not None
            assert agent.native_vad.current.upload_started is False
            soft_pcm_len = len(agent.native_vad.current.pcm_buf)
            assert soft_pcm_len >= 10 * 640

            await mic.feed(8, VOICE)
            await _until(lambda: agent.stats["turns"] == 2 and agent.turn is not None and agent.turn.done())
            appended_for_t2 = [
                base64.b64decode(e["audio"])
                for e in peer.sent
                if e["type"] == "input_audio_buffer.append"
            ][audio_appends_after_t1:]
            assert sum(len(b) for b in appended_for_t2) >= soft_pcm_len + 3 * 640
            assert "轻声起音已完整收到" in client.answers

            # Part D: Manual `flush_audio()` bypasses idle far-field filter so whispered push-to-talk still works!
            peer._vad_triggered = False
            await mic.feed(10, FARFIELD)
            assert agent.native_vad.current is not None
            assert agent.native_vad.current.upload_started is False
            agent.flush_audio()
            await _until(lambda: agent.stats["turns"] == 3 and agent.turn is not None and agent.turn.done())
            assert "手动松手已收到" in client.answers

            # Part E: Pending confirm bypasses idle far-field filter so quiet confirmation is never dropped.
            peer._vad_triggered = False
            agent._pending_confirm = _PendingConfirm(
                token="tok-quiet-cfm",
                summary="确认操作",
                cmd=ActionCommand(verb="click", args={"x": 500, "y": 500}, raw="click 500 500"),
                line="click 320 200",
                mode="drive",
                sensitive_intent=True,
                goal_text="确认",
                created_at=0.0,
            )
            await mic.feed(12, FARFIELD)
            await _until(lambda: agent.stats["turns"] == 4 and agent.turn is not None and agent.turn.done())
            assert agent._pending_confirm is None

    asyncio.run(run())


def test_owner_rms_cold_bootstrap_only_no_warm_double_poison(monkeypatch):
    """`run()` bootstraps `_owner_speech_rms_p50` and marks `owner_rms_recorded=True` ONLY on cold
    start (`<= 0.0`); once calibrated, `run()` does not double-update EMA or let a quieter
    zero-action plain reply poison the owner baseline."""
    MID_VOICE = _tone(1400)  # RMS ~989 (> 0.40 * 2121 so passes idle farfield, quieter than owner)

    async def run():
        peer = _NativeVadPeer(
            vad_replies=[
                {"transcript": "点击按钮", "reply": "click 500 500\ndone 完成\n"},
                {"transcript": "听不清的杂音", "reply": "抱歉没听清，请再说一遍。\n"},
                {"transcript": "再点一下", "reply": "click 500 500\ndone 二次完成\n"},
            ],
            vad_trigger_audio_bytes=3200,
        )
        async with _native_live(monkeypatch, [peer]) as (agent, _client, mic, _dial):
            nv = agent.native_vad
            assert nv is not None
            run_entry_recorded: list[tuple[bool, float]] = []
            rms_updates: list[float] = []
            orig_run_utterance = agent._run_utterance
            orig_record_rms = nv._record_owner_speech_rms

            async def _spy_run_utterance(*args, **kwargs):
                turn = kwargs.get("native_vad_turn")
                if turn is not None:
                    run_entry_recorded.append((bool(turn.owner_rms_recorded), float(nv._owner_speech_rms_p50)))
                return await orig_run_utterance(*args, **kwargs)

            def _spy_record_rms(rms: float) -> None:
                rms_updates.append(float(rms))
                return orig_record_rms(rms)

            monkeypatch.setattr(agent, "_run_utterance", _spy_run_utterance)
            monkeypatch.setattr(nv, "_record_owner_speech_rms", _spy_record_rms)

            # Turn 1 (cold start): `run()` bootstraps baseline and marks `owner_rms_recorded=True`.
            await mic.feed(12, VOICE)
            await _until(lambda: agent.stats["turns"] == 1 and agent.turn is not None and agent.turn.done())
            assert len(run_entry_recorded) == 1
            assert run_entry_recorded[0][0] is True
            assert run_entry_recorded[0][1] > 1500.0
            baseline_after_t1 = nv._owner_speech_rms_p50

            # Turn 2 (warm, zero-action plain reply with quieter audio):
            # `run()` MUST NOT record RMS and `finally` skips `zero_action_plain_reply` -> ZERO poisoning!
            updates_after_t1 = len(rms_updates)
            peer._vad_triggered = False
            await mic.feed(12, MID_VOICE)
            await _until(lambda: agent.stats["turns"] == 2 and agent.turn is not None and agent.turn.done())
            assert len(run_entry_recorded) == 2
            assert run_entry_recorded[1][0] is False
            assert run_entry_recorded[1][1] == pytest.approx(baseline_after_t1)
            assert len(rms_updates) == updates_after_t1
            assert nv._owner_speech_rms_p50 == pytest.approx(baseline_after_t1)

            # Turn 3 (warm, clean completed turn with quieter audio):
            # `run()` skips recording (`owner_rms_recorded=False`); only `finally` updates EMA ONCE (no double EMA)!
            peer._vad_triggered = False
            await mic.feed(12, MID_VOICE)
            await _until(lambda: agent.stats["turns"] == 3 and agent.turn is not None and agent.turn.done())
            assert len(run_entry_recorded) == 3
            assert run_entry_recorded[2][0] is False
            assert run_entry_recorded[2][1] == pytest.approx(baseline_after_t1)
            assert len(rms_updates) == updates_after_t1 + 1
            expected_single_ema = 0.8 * baseline_after_t1 + 0.2 * rms_updates[-1]
            assert nv._owner_speech_rms_p50 == pytest.approx(expected_single_ema)

    asyncio.run(run())


def test_owner_rms_cross_session_reuse_mic_profile_priority_and_cold_start_rollback(monkeypatch, tmp_path):
    """Owner RMS baseline cross-session reuse, MicProfileStore priority, and cold-start rollback:
    - Session resolves calibrated MicProfileStore `speech_rms_p50` first, else per-mic_uid runtime cache.
    - Switching mic_uid isolates cached runtime RMS so cross-mic gain mismatch cannot leak.
    - Cold-start low-volume audio (< max(gate_min_rms * 2.0, 800.0)) never writes provisional baseline.
    - Cold-start loud audio sets provisional baseline and rolls back to 0.0 on zero_action_plain_reply or empty done;
      only valid turns commit and publish to Session cache."""
    from freefall.audio.mic_calibration import MicProfileStore
    from freefall.live.qwen_native_vad import NativeVoiceTurn

    LOW_NOISE = _tone(900)  # RMS ~636.4 (< max(300*2, 800) = 800)
    FARFIELD = _tone(600)  # RMS ~424.3 (< 0.40 * 1950 = 780)

    async def run():
        # 1. Calibrated MicProfileStore injects initial_owner_speech_rms on live_start;
        # uncalibrated mic uses Session per-mic_uid cache; switching mic_uid isolates cache.
        s = Client("success").session
        s.owner = True
        s.platform = "macos"
        s.capabilities.add("seed.direct")
        s.cfg.data_dir = str(tmp_path)
        monkeypatch.setattr(Config, "api_key", lambda *args: "offline")
        monkeypatch.delenv("STARDIVE_NATIVE_VAD", raising=False)

        store = MicProfileStore(tmp_path)
        store.save_calibration(
            "mic-cal",
            "Desk Mic",
            dict(
                ambient_rms_p50=60.0,
                ambient_rms_p95=90.0,
                ambient_dbfs_p50=-54.7,
                speech_rms_p10=1200.0,
                speech_rms_p50=1950.0,
                speech_dbfs_p50=-24.5,
                speech_voiced_ratio=0.72,
                snr_db=30.2,
                nearfield_rms_threshold=320.0,
                isolation_grade="high_nearfield",
                diagnosis="ok",
            ),
        )
        await s.live_start("qwen-direct:qwen3.8-omni-flash-realtime")
        try:
            assert s.initial_owner_speech_rms == pytest.approx(1950.0)
            assert s.live.native_vad is not None
            assert s.live.native_vad._owner_speech_rms_p50 == pytest.approx(1950.0)
        finally:
            await s.live_stop()

        # Switch to uncalibrated mic-u1: starts at 0.0, records 2100.0, reuses across live_start,
        # and stays isolated when switching to mic-u2.
        store.select_mic("mic-u1", "USB Mic 1")
        await s.live_start("qwen-direct:qwen3.8-omni-flash-realtime")
        try:
            assert s.live.native_vad is not None
            assert s.live.native_vad._owner_speech_rms_p50 == 0.0
            s.live.native_vad._record_owner_speech_rms(2100.0)
            assert s._runtime_owner_rms_p50["mic-u1"] == pytest.approx(2100.0)
        finally:
            await s.live_stop()

        await s.live_start("qwen-direct:qwen3.8-omni-flash-realtime")
        try:
            assert s.live.native_vad is not None
            assert s.live.native_vad._owner_speech_rms_p50 == pytest.approx(2100.0)
        finally:
            await s.live_stop()

        store.select_mic("mic-u2", "USB Mic 2")
        await s.live_start("qwen-direct:qwen3.8-omni-flash-realtime")
        try:
            assert s.live.native_vad is not None
            assert s.live.native_vad._owner_speech_rms_p50 == 0.0
        finally:
            await s.live_stop()

        # 2. Cold-start pollution seal: low-RMS noise, loud zero_action_plain_reply, and loud bare `done`
        # all leave `_owner_speech_rms_p50 == 0.0` and never write Session cache; only valid turn commits!
        published: list[float] = []
        peer = _NativeVadPeer(
            vad_replies=[
                {"transcript": "杂音一", "reply": "抱歉没听清，请再说一遍。\n"},
                {"transcript": "杂音二", "reply": "抱歉没听清，请再说一遍。\n"},
                {"transcript": "杂音三", "reply": "done\n"},
                {"transcript": "点击按钮", "reply": "click 500 500\ndone 已点击\n"},
            ],
            vad_trigger_audio_bytes=3200,
        )
        async with _native_live(monkeypatch, [peer]) as (agent, _client, mic, _dial):
            nv = agent.native_vad
            assert nv is not None
            nv._on_owner_rms_update = published.append

            # Turn 1: Cold-start low-volume audio (< 800 RMS) + plain reply -> never sets provisional or baseline.
            await mic.feed(12, LOW_NOISE)
            await _until(lambda: agent.stats["turns"] == 1 and agent.turn is not None and agent.turn.done())
            assert nv._owner_speech_rms_p50 == 0.0
            assert published == []

            # Turn 2: Cold-start loud audio (>= 800 RMS) + zero_action_plain_reply -> provisional rolled back to 0.0!
            peer._vad_triggered = False
            await mic.feed(12, VOICE)
            await _until(lambda: agent.stats["turns"] == 2 and agent.turn is not None and agent.turn.done())
            assert nv._owner_speech_rms_p50 == 0.0
            assert nv._owner_rms_provisional is False
            assert published == []

            # Turn 3: Cold-start loud audio + empty `done` (0 actions) -> provisional rolled back to 0.0!
            peer._vad_triggered = False
            await mic.feed(12, VOICE)
            await _until(lambda: agent.stats["turns"] == 3 and agent.turn is not None and agent.turn.done())
            assert nv._owner_speech_rms_p50 == 0.0
            assert nv._owner_rms_provisional is False
            assert published == []

            # Explicit rollback helper works cleanly on a provisional turn.
            probe_turn = NativeVoiceTurn(authority=(), key=(0, "99"), onset_ts=0.0, barge_in=False)
            assert nv._set_provisional_owner_rms(probe_turn, 1800.0) is True
            assert probe_turn.provisional_owner_rms is True
            assert nv._owner_speech_rms_p50 == pytest.approx(1800.0)
            assert published == []
            assert nv.rollback_provisional_owner_rms(probe_turn) is True
            assert nv._owner_speech_rms_p50 == 0.0
            assert probe_turn.provisional_owner_rms is False

            # Turn 4: Valid action turn commits provisional baseline and notifies Session callback once!
            peer._vad_triggered = False
            await mic.feed(12, VOICE)
            await _until(lambda: agent.stats["turns"] == 4 and agent.turn is not None and agent.turn.done())
            assert nv._owner_speech_rms_p50 > 1500.0
            assert nv._owner_rms_provisional is False
            assert len(published) == 1
            assert published[0] == pytest.approx(nv._owner_speech_rms_p50)

        # 3. Direct constructor injection (`initial_owner_rms` + `on_owner_rms_update`) works on Turn 1 immediately.
        updates: list[float] = []
        peer2 = _NativeVadPeer(vad_replies=[{"reply": "done ok\n"}], vad_trigger_audio_bytes=3200)
        async with _native_live(monkeypatch, [peer2]) as (agent2, _client2, mic2, dial2):
            injected = QwenNativeVadDuplex(
                agent2,
                agent2.speaker_lock,
                agent2.native_vad.gate,
                initial_owner_rms=1950.0,
                on_owner_rms_update=updates.append,
            )
            assert injected._owner_speech_rms_p50 == pytest.approx(1950.0)
            agent2.native_vad = injected
            # Far-field speech (< 0.40 * 1950 = 780) is blocked immediately on Turn 1 with zero cold start!
            await mic2.feed(10, FARFIELD)
            await mic2.feed(20, SILENCE)
            await _until(lambda: injected.idle_farfield_filtered == 1 and injected.current is None)
            assert dial2.call_count == 0
            injected._record_owner_speech_rms(2050.0)
            assert len(updates) == 1

    asyncio.run(run())


def test_idle_farfield_sensitivity_modes_300ms_spike_rejection_and_flush_for_pause(monkeypatch):
    """Idle far-field gating:
    - Ratio scales with sensitivity mode (`quiet=0.25`, `auto=0.40`, `nearfield=0.50`).
    - 60-100 ms loud spike inside ambient noise cannot punch through the 300 ms (15-frame) window.
    - Manual mute `flush_for_pause()` enforces `_is_farfield_while_idle` instead of bypassing it."""
    from freefall.audio.mic_calibration import GateProfile
    from freefall.live.qwen_native_vad import IDLE_FARFIELD_RATIO, NativeVoiceTurn

    assert IDLE_FARFIELD_RATIO == pytest.approx(0.40)

    FARFIELD = _tone(500)  # RMS ~353.5

    async def run():
        # 1. Sensitivity-mode ratio thresholds on exact boundary RMS values (owner_rms = 2000).
        peer_modes = _NativeVadPeer(vad_replies=[], vad_trigger_audio_bytes=3200)
        async with _native_live(monkeypatch, [peer_modes]) as (agent, _client, _mic, _dial):
            nv = agent.native_vad
            assert nv is not None
            nv._owner_speech_rms_p50 = 2000.0

            def _cand(rms_samples: list[float]) -> NativeVoiceTurn:
                t = NativeVoiceTurn(authority=(), key=(0, "1"), onset_ts=0.0, barge_in=False)
                t.voiced_rms_samples = list(rms_samples)
                return t

            # quiet -> 0.25 * 2000 = 500
            nv.gate.profile = GateProfile(min_rms=160.0, hold_min_rms=110.0, sensitivity_mode="quiet")
            assert nv._is_farfield_while_idle(_cand([480.0] * 10)) is True
            assert nv._is_farfield_while_idle(_cand([520.0] * 10)) is False

            # auto -> 0.40 * 2000 = 800
            nv.gate.profile = GateProfile(min_rms=300.0, hold_min_rms=200.0, sensitivity_mode="auto")
            assert nv._is_farfield_while_idle(_cand([780.0] * 10)) is True
            assert nv._is_farfield_while_idle(_cand([820.0] * 10)) is False

            # nearfield -> 0.50 * 2000 = 1000
            nv.gate.profile = GateProfile(min_rms=520.0, hold_min_rms=320.0, sensitivity_mode="nearfield")
            assert nv._is_farfield_while_idle(_cand([980.0] * 10)) is True
            assert nv._is_farfield_while_idle(_cand([1020.0] * 10)) is False

            # 300ms window anti-spike: 10 low frames + 4 loud spike frames (80ms) -> median stays low!
            nv.gate.profile = GateProfile(min_rms=300.0, hold_min_rms=200.0, sensitivity_mode="auto")
            assert nv._is_farfield_while_idle(_cand([350.0] * 10 + [2500.0] * 4)) is True
            # 10 low frames + 5 loud spike frames (100ms) -> last 15 frames have 10 low + 5 high -> still low!
            assert nv._is_farfield_while_idle(_cand([350.0] * 10 + [2500.0] * 5)) is True
            # Sustained soft-onset owner speech (10 low + 8 loud = 160ms) -> last 15 frames have 7 low + 8 high -> passes!
            assert nv._is_farfield_while_idle(_cand([350.0] * 10 + [2500.0] * 8)) is False

        # 2. End-to-end: 80ms laugh spike inside far-field chatter is blocked, AND `flush_for_pause()`
        # on deferred idle far-field noise discards instead of uploading!
        peer = _NativeVadPeer(
            vad_replies=[{"transcript": "不应上云", "reply": "click 500 500\ndone 误触发\n"}],
            vad_trigger_audio_bytes=3200,
        )
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, dial):
            nv = agent.native_vad
            assert nv is not None
            nv._owner_speech_rms_p50 = 2100.0

            # 10 frames FARFIELD + 4 frames (80ms) loud laugh spike + silence -> must NOT dial or upload!
            await mic.feed(10, FARFIELD)
            await mic.feed(4, VOICE)
            assert nv.current is not None and nv.current.upload_started is False
            await mic.feed(20, SILENCE)
            await _until(lambda: nv.idle_farfield_filtered == 1 and nv.current is None)
            assert dial.call_count == 0
            assert client.commands == []

            # Manual mute (`flush_for_pause`) while deferred far-field noise is open -> discarded, 0 WS uploads!
            await mic.feed(10, FARFIELD)
            assert nv.current is not None and nv.current.upload_started is False
            assert nv.flush_for_pause() is True
            await nv.events.join()
            await _until(lambda: nv.idle_farfield_filtered == 2 and nv.current is None)
            assert dial.call_count == 0
            assert client.commands == []

    asyncio.run(run())


def test_deferred_barge_hold_160ms_high_noise_backoff_and_task_end_noise_race(monkeypatch):
    """Busy barge-in anti-freeze & anti-race invariants:
    1. Phase-1 HOLD defers from 100 ms onset until `barge_in_ready()` (160 ms continuous voiced) and non-farfield.
    2. >= 3 `barge_absorbed` within 15 s activates busy high-noise backoff: far-field threshold rises to 0.55x,
       and candidates < 0.65 * owner_rms run non-blocking async probe without engaging HOLD (abort still stops!).
    3. Task-end race sealed: `_handle_busy_probe_result` checks far-field & `absorb` BEFORE `not actually_busy`;
       `_maybe_start_upload` / `hold_timeout` discard sub-threshold busy-onset candidates when old task ends."""
    from freefall.live.qwen_native_vad import BUSY_HIGH_NOISE_FARFIELD_RATIO

    MID_HIGH_NOISE_FF = _tone(1350)  # RMS ~954.6 (~0.45 * VOICE 2121: > 0.35x normal, < 0.55x high-noise)
    MID_NONBLOCKING = _tone(1800)  # RMS ~1272.8 (~0.60 * VOICE 2121: >= 0.55x, < 0.65x high-noise)
    FARFIELD = _tone(600)  # RMS ~424.3

    async def run():
        # Part 1: Deferred Phase-1 HOLD (5 frames = 100ms does NOT hold; 8 frames = 160ms DOES hold).
        hold_1 = asyncio.Event()
        now_1 = [100.0]
        peer1 = _NativeVadPeer(
            vad_replies=[{"transcript": "点击按钮", "reply": "click 500 500\n"}],
            manual_replies=["click 900 900\n", "done 完成\n"],
            hold_manual_event=hold_1,
            vad_trigger_audio_bytes=3200,
        )
        async with _native_live(monkeypatch, [peer1], clock=lambda: now_1[0]) as (agent, client, mic, dial):
            probe_reply = ["嗯"]
            agent.native_vad._busy_probe_transcriber = lambda _pcm: asyncio.sleep(0, result=probe_reply[0])

            await mic.feed(12, VOICE)
            await _until(lambda: any(e["type"] == "response.create" for e in peer1.sent))
            assert agent._busy is True
            assert agent.native_vad._owner_speech_rms_p50 > 1500.0

            # 100 ms onset (5 frames) -> HOLD MUST NOT engage!
            await mic.feed(5, VOICE)
            assert agent.holding_input() is False
            # 3 more frames -> 160 ms continuous voiced (`barge_in_ready()`) -> NOW HOLD engages!
            await mic.feed(3, VOICE)
            assert agent.holding_input() is True
            # Silence resolves probe as `absorb` ("嗯"), releasing HOLD cleanly (#1 of 3).
            await mic.feed(12, SILENCE)
            await _until(lambda: agent.native_vad.barge_absorbed == 1 and not agent.holding_input())

            # Trigger 2 more absorbs within 15 s (#2 and #3) -> enters busy high-noise state!
            for expected_abs in (2, 3):
                now_1[0] += 1.0
                await mic.feed(10, VOICE)
                await mic.feed(12, SILENCE)
                await _until(lambda n=expected_abs: agent.native_vad.barge_absorbed == n and agent.native_vad.current is None)

            assert agent.native_vad._is_busy_high_noise() is True
            assert agent.native_vad._busy_farfield_ratio() == pytest.approx(BUSY_HIGH_NOISE_FARFIELD_RATIO)

            # In high-noise state: ~0.45x candidate (< 0.55x) is treated as far-field (NO HOLD, absorbed even for steer!).
            probe_reply[0] = "不对，点上面那个"
            await mic.feed(10, MID_HIGH_NOISE_FF)
            assert agent.holding_input() is False
            await mic.feed(12, SILENCE)
            await _until(lambda: agent.native_vad.barge_absorbed == 4 and agent.native_vad.current is None)
            assert agent.stats["barge_ins"] == 0

            # In high-noise state: ~0.60x candidate (0.55x <= rms < 0.65x) runs non-blocking probe WITHOUT HOLD,
            # and explicit "停" still immediately aborts the active task!
            probe_reply[0] = "停"
            await mic.feed(10, MID_NONBLOCKING)
            assert agent.holding_input() is False
            await mic.feed(12, SILENCE)
            await _until(lambda: agent.native_vad.barge_aborts == 1 and not agent._busy)
            assert client.answers[-1] == "已停止"
            assert dial.call_count == 1

            # Advancing clock past 15 s exits high-noise state cleanly.
            now_1[0] += 16.0
            assert agent.native_vad._is_busy_high_noise() is False

        # Part 2: Task-end noise race in `_handle_busy_probe_result` — old task finishes WHILE
        # probing `"哈哈哈"` (`absorb`) or far-field noise -> MUST discard, NEVER upload as new turn!
        for label, tone_pkt, probe_text in (
            ("absorb_after_task_end", VOICE, "哈哈哈"),
            ("farfield_after_task_end", FARFIELD, "打开计算器"),
        ):
            hold_2 = asyncio.Event()
            probe_started = asyncio.Event()
            probe_gate = asyncio.Event()
            peer2_a = _NativeVadPeer(
                vad_replies=[{"transcript": "点击按钮", "reply": "click 500 500\n"}],
                manual_replies=["done 任务一完成\n"],
                hold_manual_event=hold_2,
                vad_trigger_audio_bytes=3200,
            )
            peer2_b = _NativeVadPeer(
                vad_replies=[{"transcript": probe_text, "reply": "click 900 900\ndone 误抢跑\n"}],
                vad_trigger_audio_bytes=3200,
            )
            async with _native_live(monkeypatch, [peer2_a, peer2_b]) as (agent2, client2, mic2, dial2):
                async def _gated_probe(_pcm: bytes, *, txt=probe_text) -> str | None:
                    probe_started.set()
                    await probe_gate.wait()
                    return txt

                agent2.native_vad._busy_probe_transcriber = _gated_probe
                await mic2.feed(12, VOICE)
                await _until(lambda: any(e["type"] == "response.create" for e in peer2_a.sent))
                assert agent2.native_vad._owner_speech_rms_p50 > 1500.0

                # Busy candidate enters probe; old task finishes BEFORE probe returns!
                await mic2.feed(10, tone_pkt)
                await mic2.feed(10, SILENCE)
                await _until(lambda: probe_started.is_set())
                hold_2.set()
                await _until(lambda: not agent2._busy)

                probe_gate.set()
                await _until(lambda: agent2.native_vad.barge_absorbed == 1 and agent2.native_vad.current is None)
                assert dial2.call_count == 1, label
                assert client2.commands == ["click 320 200"], label

        # Part 3: Unprobed busy-onset candidate (`c.barge_in == True`) below high-noise 0.55x floor
        # when old task finishes -> `_maybe_start_upload` discards immediately instead of uploading!
        hold_3 = asyncio.Event()
        now_3 = [200.0]
        peer3_a = _NativeVadPeer(
            vad_replies=[{"transcript": "点击按钮", "reply": "click 500 500\n"}],
            manual_replies=["done 任务完成\n"],
            hold_manual_event=hold_3,
            vad_trigger_audio_bytes=3200,
        )
        peer3_b = _NativeVadPeer(
            vad_replies=[{"transcript": "杂音抢跑", "reply": "click 900 900\ndone 误抢跑\n"}],
            vad_trigger_audio_bytes=3200,
        )
        async with _native_live(monkeypatch, [peer3_a, peer3_b], clock=lambda: now_3[0]) as (agent3, client3, mic3, dial3):
            nv3 = agent3.native_vad
            assert nv3 is not None
            nv3._enable_busy_probe = False
            await mic3.feed(12, VOICE)
            await _until(lambda: any(e["type"] == "response.create" for e in peer3_a.sent))
            # Seed high-noise window (>= 3 absorbs in 15 s).
            for _ in range(3):
                nv3._inc_barge_absorbed()
            assert nv3._is_busy_high_noise() is True

            # Start a busy candidate at ~0.45x owner RMS (5 frames = 100ms, unprobed, < 0.55x high-noise floor).
            await mic3.feed(5, MID_HIGH_NOISE_FF)
            assert nv3.current is not None and nv3.current.barge_in is True and nv3.current.upload_started is False
            # Old task finishes right now!
            hold_3.set()
            await _until(lambda: not agent3._busy)
            # Next audio chunk hits `_maybe_start_upload` with `not actually_busy` -> discarded, NOT uploaded!
            await mic3.feed(1, MID_HIGH_NOISE_FF)
            await _until(lambda: nv3.current is None)
            assert dial3.call_count == 1
            assert client3.commands == ["click 320 200"]

    asyncio.run(run())


def test_normal_first_voice_turn_waits_for_late_sensitive_transcript(monkeypatch):
    """P0 race guard: when `enable_transcription` is True, normal first-turn voice passes
    `wait_for_transcript_s = 0.30` so a late `transcription.completed` arriving right after
    `response.done` still populates `c.transcript` and triggers `sensitive_intent` confirmation."""

    class _LateSensitiveTranscriptPeer(_NativeVadPeer):
        def _emit_vad_completion(self, spec: dict[str, object]) -> None:
            iid = self._next_item_id("vad_audio")
            out_id = self._next_item_id("vad_out")
            self.inbox.put_nowait(json.dumps({"type": "input_audio_buffer.speech_stopped"}))
            self.inbox.put_nowait(json.dumps({"type": "input_audio_buffer.committed", "item_id": iid}))
            self.inbox.put_nowait(json.dumps({"type": "conversation.item.created", "item": {"id": iid, "role": "user"}}))
            self.inbox.put_nowait(json.dumps({"type": "response.created"}))
            reply = str(spec.get("reply") or "")
            if reply:
                self.inbox.put_nowait(json.dumps({"type": "response.text.delta", "delta": reply}))
            self.inbox.put_nowait(
                json.dumps(
                    {
                        "type": "response.done",
                        "response": {
                            "status": "completed",
                            "output": [{"id": out_id}],
                            "usage": {"input_tokens": 120, "output_tokens": 12},
                        },
                    }
                )
            )
            transcript = str(spec.get("transcript") or "")
            if transcript:
                async def _send_late() -> None:
                    await asyncio.sleep(0.04)
                    self.inbox.put_nowait(
                        json.dumps(
                            {
                                "type": "conversation.item.input_audio_transcription.completed",
                                "item_id": iid,
                                "transcript": transcript,
                            }
                        )
                    )

                self._pending_tasks.append(asyncio.create_task(_send_late()))

    async def run():
        seen_wait_args: list[float] = []
        seen_transcripts: list[str] = []
        peer = _LateSensitiveTranscriptPeer(
            vad_replies=[{"transcript": "给主播打赏100元", "reply": "click 500 500\ndone 完成\n"}],
            vad_trigger_audio_bytes=3200,
        )
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, _dial):
            orig_read = agent.adapter.read_native_vad_turn
            orig_run = agent._run_utterance

            async def _spy_read(*args, **kwargs):
                seen_wait_args.append(float(kwargs.get("wait_for_transcript_s", 0.0)))
                return await orig_read(*args, **kwargs)

            async def _spy_run(*args, **kwargs):
                seen_transcripts.append(str(kwargs.get("local_transcript") or ""))
                return await orig_run(*args, **kwargs)

            monkeypatch.setattr(agent.adapter, "read_native_vad_turn", _spy_read)
            monkeypatch.setattr(agent, "_run_utterance", _spy_run)
            await mic.feed(12, VOICE)
            await _until(lambda: agent.stats["turns"] == 1 and agent.turn is not None and agent.turn.done())

            assert seen_wait_args == [pytest.approx(0.30)]
            assert seen_transcripts == ["给主播打赏100元"]
            cmd_events = [e for e in client.all_events if e.get("type") == "computer.commands"]
            assert cmd_events
            cmd_items = (cmd_events[0].get("data") or {}).get("cmds") or []
            assert cmd_items and cmd_items[0].get("sensitive_intent") is True

    asyncio.run(run())
