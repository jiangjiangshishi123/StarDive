"""Mic-off text prepares only its own WebSocket alongside local JPEG scaling."""

from __future__ import annotations

import asyncio
import base64
import json
from contextlib import asynccontextmanager, suppress

import pytest

from freefall.config import RAIXIS_STARDIVE
from freefall.live.qwen_direct import QwenDirectLiveAgent
from freefall.stardive.adapters.qwen_realtime import HostedError, QwenRealtimeAdapter
from test_qwen_live_text_input import _make_session, _send

_QUERY = "请只读出屏幕里的项目编号，不要操作。"


class _Peer:
    def __init__(self):
        self.closed = 0
        self.sent = []
        self.events = [
            {"type": "session.created"},
            {"type": "session.updated"},
            {"type": "response.text.delta", "delta": "done 合成答复\n"},
            {"type": "response.done", "response": {"status": "completed"}},
        ]

    async def recv(self):
        return json.dumps(self.events.pop(0))

    async def send(self, raw):
        self.sent.append(json.loads(raw))

    async def close(self):
        self.closed += 1


@asynccontextmanager
async def _typed(monkeypatch, *, hosted=False):
    session, client = _make_session(monkeypatch)
    session.voice_session_id = "fixture"
    options = {"spec": RAIXIS_STARDIVE} if hosted else {"adapter": QwenRealtimeAdapter("offline", max_hot_ws_turns=4)}
    agent = session._qwen_text_agent = QwenDirectLiveAgent(
        session, **options, speak=False, stream_audio_live=False, db_path=":memory:"
    )
    adapter = agent.adapter
    assert agent.duplex.native_stream and session.live is None
    peers = []

    async def dial():
        peer = _Peer()
        peers.append(peer)
        return peer

    monkeypatch.setattr(adapter, "_dial", dial)
    try:
        async with asyncio.timeout(10):  # Deadlock guard, not a latency assertion.
            yield session, agent, client, peers
    finally:
        await session.close()


def _released(agent):
    assert agent.adapter._ws is None and agent.adapter._handshake_ws is None
    assert agent.duplex.transport._turn is None and agent.duplex.transport._warmup is None


@pytest.mark.parametrize("hosted", [False, True])
def test_text_dial_and_scale_overlap_without_early_writes(monkeypatch, hosted):
    async def run():
        async with _typed(monkeypatch, hosted=hosted) as (_, agent, client, peers):
            dial, scale = agent.adapter._dial, agent._run_vision
            scaling, dialing = asyncio.Event(), asyncio.Event()
            prepared, ack = asyncio.Event(), asyncio.Event()
            images = []

            async def connect():
                dialing.set()
                await scaling.wait()
                peer = await dial()
                recv = peer.recv

                async def receive():
                    data = await recv()
                    if json.loads(data)["type"] == "session.updated":
                        assert prepared.is_set()
                        assert [ev["type"] for ev in peer.sent] == ["session.update"]
                        ack.set()
                    return data

                peer.recv = receive
                return peer

            async def resize(*args, **kwargs):
                scaling.set()
                await dialing.wait()
                image = await scale(*args, **kwargs)
                assert not any(peer.sent for peer in peers)
                images.append(image.jpeg)
                prepared.set()
                return image

            monkeypatch.setattr(agent.adapter, "_dial", connect)
            monkeypatch.setattr(agent, "_run_vision", resize)
            await agent.run_text_once(_QUERY)
            assert prepared.is_set() and ack.is_set()
            assert len(peers) == len(images) == 1 and peers[0].closed == 1
            events = peers[0].sent
            kinds = [ev["type"] for ev in events]
            assert kinds.count("response.create") == kinds.count("input_audio_buffer.commit") == 1
            assert kinds.count("conversation.item.create") == kinds.count("input_audio_buffer.append") == 1
            assert [base64.b64decode(ev["image"]) for ev in events if "image" in ev] == images
            assert all(not any(base64.b64decode(ev["audio"])) for ev in events if "audio" in ev)
            assert sum(_QUERY in str(ev["item"]) for ev in events if "item" in ev) == 1
            assert [msg["data"]["text"] for msg in client.messages if msg["type"] == "say"] == ["合成答复"]
            assert not any(msg["type"] == "computer.commands" for msg in client.messages)
            _released(agent)

    asyncio.run(run())


@pytest.mark.parametrize(
    "change",
    [
        "held",
        "scope",
        "discard",
        "owner",
        "session",
        "confirm",
        "input",
        "stop",
        "takeover",
        "revoke",
        "cancel",
        "scale_error",
        "store_error",
    ],
)
def test_abandoned_text_preparation_closes_without_upload(monkeypatch, change):
    async def run():
        async with _typed(monkeypatch) as (session, agent, client, peers):
            connected, resume = asyncio.Event(), asyncio.Event()
            dial, scale = agent.adapter._dial, agent._run_vision

            async def connect():
                peer = await dial()
                connected.set()
                return peer

            async def resize(*args, **kwargs):
                await resume.wait()
                if change in {"scale_error", "store_error"}:
                    raise ValueError("synthetic image error")
                return await scale(*args, **kwargs)

            monkeypatch.setattr(agent.adapter, "_dial", connect)
            monkeypatch.setattr(agent, "_run_vision", resize)
            query = _QUERY
            if change == "store_error":
                query = "找一下列表中的合成项目"
                queue_goal = agent.context.queue_goal

                def fail_at_teardown(title, status, **kwargs):
                    if status != "active":
                        raise RuntimeError("synthetic storage error")
                    return queue_goal(title, status, **kwargs)

                monkeypatch.setattr(agent.context, "queue_goal", fail_at_teardown)
            task = asyncio.create_task(agent.run_text_once(query))
            try:
                await connected.wait()
                assert len(peers) == 1 and not peers[0].sent
                if change == "held":
                    await _send(session, "client.state", frames_held="secure")
                elif change == "scope":
                    session.mode = "background"
                elif change == "discard":
                    session.ring.newest().meta["discarded"] = True
                elif change == "owner":
                    session.owner = False
                elif change == "session":
                    session.voice_session_id = "changed"
                elif change == "input":
                    agent.record_takeover("input")
                elif change == "confirm":
                    session._pending_confirms["synthetic"] = "pending"
                elif change == "revoke":
                    agent.revoke_memory()
                elif change in {"stop", "takeover"}:
                    if change == "takeover":
                        agent.record_takeover("input")
                    agent.cancel_tools()
                elif change == "cancel":
                    task.cancel()
                resume.set()
                if change == "scale_error":
                    with pytest.raises(ValueError, match="synthetic image error"):
                        await task
                elif change == "store_error":
                    with pytest.raises(RuntimeError, match="synthetic storage error"):
                        await task
                elif change in {"cancel", "stop", "takeover", "revoke"}:
                    with pytest.raises(asyncio.CancelledError):
                        await task
                else:
                    await task
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            assert len(peers) == peers[0].closed == 1
            assert not peers[0].sent
            if change in {"owner", "session", "confirm", "input"}:
                assert any(msg["type"] == "error" and "已变化" in msg["data"]["message"] for msg in client.messages)
                assert not agent.context._window_turns and not agent.context.dialogue_history
                assert not agent.context.history_frame_steps() and not agent._last_reported_goal
            assert not any(msg["type"] == "computer.commands" for msg in client.messages)
            _released(agent)

    asyncio.run(run())


@pytest.mark.parametrize("hosted", [False, True])
def test_early_refusal_is_consumed_once_and_next_task_dials_fresh(monkeypatch, hosted):
    async def run():
        async with _typed(monkeypatch, hosted=hosted) as (_, agent, client, peers):
            dial, scale = agent.adapter._dial, agent._run_vision
            refused = asyncio.Event()
            attempts = []

            async def connect():
                attempts.append(None)
                if not refused.is_set():
                    refused.set()
                    raise HostedError("synthetic refusal", status_code=403)
                return await dial()

            async def resize(*args, **kwargs):
                await refused.wait()
                return await scale(*args, **kwargs)

            monkeypatch.setattr(agent.adapter, "_dial", connect)
            monkeypatch.setattr(agent, "_run_vision", resize)
            await agent.run_text_once(_QUERY)
            assert len(attempts) == 1 and not peers and not agent.stats["transient_retries"]
            _released(agent)
            await agent.run_text_once("请只读出屏幕上的合成颜色，不要操作。")
            assert len(attempts) == 2 and len(peers) == 1 and peers[0].closed == 1
            assert sum(ev["type"] == "response.create" for ev in peers[0].sent) == 1
            assert sum("合成答复" in str(msg) for msg in client.messages if msg["type"] == "say") == 1
            _released(agent)

    asyncio.run(run())


def test_non_realtime_routes_do_not_prepare_text_socket(monkeypatch):
    async def run():
        async with _typed(monkeypatch) as (session, agent, _, peers):
            session.owner = False
            with pytest.raises(ValueError):
                await _send(session, "input.text.append", text=_QUERY, live_provider=RAIXIS_STARDIVE)
            session.owner = True

            session.capabilities.add("app.quit")
            session.owner_proof = "fixture"
            await agent.run_text_once("退出 StarDive")
            assert agent._pending_confirm is not None
            await agent.run_text_once("取消")
            assert agent._pending_confirm is None
            await agent.run_text_once("往下滑")
            assert agent.stats["local_fast_lane_hits"] == 1
            routes = []

            async def long_answer(*args, **kwargs):
                routes.append("long")
                return "合成长答", "done"

            async def file_result(*args, **kwargs):
                routes.append("file")
                return "合成文件", "done"

            monkeypatch.setattr(agent, "_try_slow_brain_qa", long_answer)
            await agent.run_text_once("请总结屏幕中的文章，不要操作。")
            monkeypatch.setattr(agent, "_try_codex_slow_brain", file_result)
            await agent.run_text_once("请帮我生成一份可编辑的演示文稿。")
            assert routes == ["long", "file"]
            assert not peers
            _released(agent)

    asyncio.run(run())


@pytest.mark.parametrize("boundary", ["held", "stopping", "no_image"])
def test_invalid_capture_never_dials(monkeypatch, boundary):
    async def run():
        async with _typed(monkeypatch) as (session, agent, _, peers):
            if boundary == "held":
                await _send(session, "client.state", frames_held="secure")
            elif boundary == "stopping":
                session.stopping = True
            else:
                session.ring.newest().meta["discarded"] = True
                agent.heartbeat_s = 0
            await agent.run_text_once(_QUERY)
            assert not peers
            _released(agent)

    asyncio.run(run())


@pytest.mark.parametrize("change", ["expire", "owner", "stop", "scope", "expire_owner"])
def test_configuration_ack_is_still_required_under_one_deadline(monkeypatch, change):
    async def run():
        async with _typed(monkeypatch, hosted=change == "expire_owner") as (session, agent, _, peers):
            dial, scale = agent.adapter._dial, agent._run_vision
            transport = agent.duplex.transport
            waiting, release = asyncio.Event(), asyncio.Event()
            loop = asyncio.get_running_loop()
            real_time = loop.time
            offset = 0.0
            monkeypatch.setattr(loop, "time", lambda: real_time() + offset)
            deadline = None

            async def resize(*args, **kwargs):
                nonlocal deadline, offset
                assert deadline is None, "a revoked request started preparing another model call"
                deadline = transport._turn.deadline
                offset = transport._handshake_timeout_s / 2
                return await scale(*args, **kwargs)

            async def connect():
                peer = await dial()
                recv = peer.recv

                async def receive():
                    data = await recv()
                    if json.loads(data)["type"] == "session.updated":
                        waiting.set()
                        await release.wait()
                    return data

                peer.recv = receive
                return peer

            monkeypatch.setattr(agent.adapter, "_dial", connect)
            monkeypatch.setattr(agent, "_run_vision", resize)
            task = asyncio.create_task(agent.run_text_once(_QUERY))
            try:
                await waiting.wait()
                assert transport._turn.deadline == deadline
                assert [ev["type"] for ev in peers[0].sent] == ["session.update"]
                if change in {"expire", "expire_owner"}:
                    if change == "expire_owner":
                        session.owner = False
                    offset = transport._handshake_timeout_s
                else:
                    if change == "owner":
                        session.owner = False
                    elif change == "stop":
                        agent.cancel_tools()
                    else:
                        session.mode = "background"
                    release.set()
                if change == "stop":
                    with pytest.raises(asyncio.CancelledError):
                        await task
                else:
                    await task
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            assert len(peers) == peers[0].closed == 1
            assert [ev["type"] for ev in peers[0].sent] == ["session.update"]
            assert not agent.stats["transient_retries"]
            if change == "expire":
                assert agent.stats["last_error"] == "TimeoutError"
            elif change != "stop":
                assert agent.stats["last_error"] == "scope_changed"
                assert not agent.context._window_turns and not agent.context.history_frame_steps()
            _released(agent)

    asyncio.run(run())


def test_cancel_during_dial_retires_late_socket_before_next_request(monkeypatch):
    async def run():
        async with _typed(monkeypatch) as (_, agent, _, peers):
            dial, scale = agent.adapter._dial, agent._run_vision
            dialing = asyncio.Event()

            async def late():
                peer = await dial()
                dialing.set()
                with suppress(asyncio.CancelledError):
                    await asyncio.Event().wait()
                return peer

            async def resize(*args, **kwargs):
                await asyncio.Event().wait()

            monkeypatch.setattr(agent.adapter, "_dial", late)
            monkeypatch.setattr(agent, "_run_vision", resize)
            task = asyncio.create_task(agent.run_text_once("只读合成编号 PENDING-13"))
            await dialing.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert len(peers) == peers[0].closed == 1 and not peers[0].sent
            _released(agent)
            monkeypatch.setattr(agent.adapter, "_dial", dial)
            monkeypatch.setattr(agent, "_run_vision", scale)
            await agent.run_text_once(_QUERY)
            assert len(peers) == 2 and peers[1].closed == 1 and not peers[0].sent
            assert "PENDING-13" not in str(peers[1].sent)
            assert sum(_QUERY in str(ev.get("item")) for ev in peers[1].sent) == 1
            _released(agent)

    asyncio.run(run())


@pytest.mark.parametrize("serial", ["voice", "compaction"])
def test_non_eligible_text_keeps_serial_path(monkeypatch, serial):
    async def run():
        async with _typed(monkeypatch) as (_, agent, _, peers):
            if serial == "voice":
                agent.stream_audio_live = True
            else:
                agent.adapter.max_hot_ws_turns = None
            dial, scale = agent.adapter._dial, agent._run_vision
            events = []

            async def connect():
                events.append("dial")
                return await dial()

            async def resize(*args, **kwargs):
                image = await scale(*args, **kwargs)
                events.append("scaled")
                return image

            monkeypatch.setattr(agent.adapter, "_dial", connect)
            monkeypatch.setattr(agent, "_run_vision", resize)
            await agent.run_text_once(_QUERY)
            assert events == ["scaled", "dial"]
            assert len(peers) == peers[0].closed == 1
            assert sum(ev["type"] == "response.create" for ev in peers[0].sent) == 1
            _released(agent)

    asyncio.run(run())


@pytest.mark.parametrize("hosted", [True, False])
@pytest.mark.parametrize("stage", ["dial", "session.created", "session.updated"])
@pytest.mark.parametrize("change", ["held", "scope", "agent", "turn", "latch", "stop"])
def test_preparation_failure_belongs_to_the_current_text_turn(monkeypatch, hosted, stage, change):
    async def run():
        async with _typed(monkeypatch, hosted=hosted) as (s, agent, client, peers):
            entered = asyncio.Event()
            release = asyncio.Event()
            trace = []
            original = agent._emit_diag_trace

            def observe(**fields):
                trace.append(fields)
                original(**fields)

            async def hold():
                entered.set()
                await release.wait()

            async def connect():
                if stage == "dial":
                    await hold()
                peer = _Peer()
                peers.append(peer)
                recv = peer.recv

                async def receive():
                    message = await recv()
                    if json.loads(message)["type"] == stage:
                        await hold()
                    return message

                peer.recv = receive
                return peer

            monkeypatch.setattr(agent, "_emit_diag_trace", observe)
            monkeypatch.setattr(agent.adapter, "_dial", connect)
            task = asyncio.create_task(agent.run_text_once(_QUERY))
            successor = None
            try:
                await entered.wait()
                if change == "held":
                    await _send(s, "client.state", frames_held="secure")
                elif change == "scope":
                    s.mode = "background"
                elif change == "turn":
                    successor = asyncio.create_task(asyncio.Event().wait())
                    agent._active_turn = successor
                elif change == "agent":
                    s._qwen_text_agent = None
                elif change == "stop":
                    s.stopping = True
                else:
                    agent._cancel_event.set()
                release.set()
                result = (await asyncio.gather(task, return_exceptions=True))[0]
                notes = [
                    event["data"].get("message") or event["data"].get("text")
                    for event in client.messages
                    if event["type"] in ("say", "live.transcript", "error")
                ]
                if change in ("agent", "turn", "stop", "latch"):
                    assert not notes
                    if change in ("agent", "turn"):
                        assert isinstance(result, asyncio.CancelledError)
                else:
                    assert result is None and len(notes) == 1
                    assert ("暂停" if change == "held" else "范围") in notes[0]
                    if stage == "session.updated":
                        expected = "frame_held" if change == "held" else "scope_changed"
                        assert [e.get("err") for e in trace if e.get("ev") == "step"] == [expected]
                if successor is not None:
                    assert agent._active_turn is successor and not successor.done()
                assert not any(event["type"] == "computer.commands" for event in client.messages)
                for peer in peers:
                    assert peer.closed == 1
                    assert all(e["type"] == "session.update" for e in peer.sent)
                assert len(peers) == 1 and not agent.context._window_turns
                assert not agent.context.dialogue_history
                _released(agent)
            finally:
                release.set()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                if successor is not None:
                    successor.cancel()
                    await asyncio.gather(successor, return_exceptions=True)
                    agent._active_turn = None
                s._qwen_text_agent = agent
                s.stopping = False

    asyncio.run(run())
