"""One live question can reach long-form routing before and after the native stream."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

import brain_host
from freefall.config import Config
from freefall.live.qwen_direct import QwenDirectLiveAgent
from freefall.live.qwen_native_vad import NativeVoiceTurn
from freefall.providers.base import ProviderError
from freefall.server.session import Session
from freefall.stardive.adapters import qwen_realtime
from test_qwen_native_vad import VOICE, _native_live, _NativeVadPeer, _RecordingClient, _until
from test_smart_memory_and_slowbrain import _frame, _RecordingWS, _ScriptedFastAdapter

_QUERY = "帮我写一个600字的总结"
_OTHER = "帮我写一个200字的新年祝词"
_CASES = json.loads(
    (Path(__file__).parents[1] / "protocol/client-contract/live_longform_cases.json").read_text("utf-8")
)
_DRAFT = _CASES["draft"]["text"]
_FAST = "备用简答"
_FINISHED = _CASES["next_answer"]["text"]


class _FailOnce:
    """The second call would succeed, making a hidden extra attempt observable."""

    supports_images = True

    def __init__(self, draft="", failure=ProviderError, before_failure=None):
        self.draft = draft
        self.failure = failure
        self.before_failure = before_failure
        self.calls = []
        self.closed = 0

    async def stream(self, messages, *, images=(), **kwargs):
        self.calls.append((messages, len(images)))
        try:
            if len(self.calls) == 1:
                yield self.draft
                if self.before_failure:
                    self.before_failure()
                if self.failure:
                    raise self.failure("synthetic")
            else:
                yield _FINISHED
        finally:
            self.closed += 1


def _client(monkeypatch, platform="macos"):
    monkeypatch.delenv("STARDIVE_SLOW_BRAIN", raising=False)
    brain_host.as_brain_host(monkeypatch, platform)
    client = _RecordingClient()
    client.session.platform = platform
    client.session.capture_mode = "screen"
    client.session.set_memory("中文", enabled=True)
    return client


def _peer(query=_QUERY, reply=f"done {_FAST}\n"):
    return _NativeVadPeer(vad_replies=[{"transcript": query, "reply": reply}])


def _output(client):
    return [
        (e["type"], e["data"])
        for e in client.all_events
        if e["type"] in {"error", "say", "computer.commands", "frame.request"}
        or (e["type"] == "live.transcript" and e["data"]["role"] == "agent")
    ]


def _text(text, *, final=True):
    return "live.transcript", {"role": "agent", "text": text, "final": final}


_INTERRUPTED = "live.transcript", _CASES["interruption"]
_BLOCKED = _CASES["blocked_before_draft"]


async def _speak(agent, mic):
    previous = agent.turn
    await mic.feed(12, VOICE)
    await _until(lambda: agent.turn is not None and agent.turn is not previous and agent.turn.done())


@pytest.mark.parametrize("platform", ["macos", "windows"])
@pytest.mark.parametrize(
    ("draft", "failure"),
    [("", ProviderError), (" ", None), ("", TimeoutError), (_DRAFT, ProviderError), (_DRAFT, TimeoutError)],
)
def test_same_native_transcript_uses_only_one_longform_attempt(monkeypatch, platform, draft, failure):
    async def run():
        peer = _peer()
        async with _native_live(monkeypatch, [peer], client=_client(monkeypatch, platform)) as (a, client, mic, dial):
            provider = a._slow_provider = _FailOnce(draft, failure)
            await _speak(a, mic)
            assert len(provider.calls) == provider.closed == 1
            assert dial.call_count == 1
            assert provider.calls[0][1] <= 1
            assert not any(e["type"] == "response.create" for e in peer.sent)
            assert a.stats["slow_brain_turns"] == 0
            if draft.strip():
                assert _output(client) == [_text(_DRAFT, final=False), _INTERRUPTED]
                assert not a.context.dialogue_history
                assert not a._last_reported_goal
                assert not a.s.coordinator.store.list_events(kinds=("assistant_reply",))
                assert all(not turn.assistant_text for turn in a.context._window_turns)
            else:
                assert _output(client) == [_text(_FAST)]
                assert [t.assistant_text for t in a.context.dialogue_history] == [_FAST]

    asyncio.run(run())


@pytest.mark.parametrize("draft", ["", _DRAFT])
def test_new_utterance_can_repeat_a_failed_request(monkeypatch, draft):
    async def run():
        peer = _peer()
        async with _native_live(monkeypatch, [peer, _peer()], client=_client(monkeypatch)) as (a, client, mic, _):
            provider = a._slow_provider = _FailOnce(draft)
            await _speak(a, mic)
            peer._vad_triggered = False
            peer.vad_replies.append({"transcript": _QUERY, "reply": f"done {_FAST}\n"})
            assert not a._closed and not a._audio_paused and not a._busy
            await _speak(a, mic)
            assert len(provider.calls) == provider.closed == 2
            assert a.stats["slow_brain_turns"] == 1
            assert _output(client)[-2:] == [_text(_FINISHED, final=False), _text(_FINISHED)]
            assert a.context.dialogue_history[-1].assistant_text == _FINISHED

    asyncio.run(run())


def _late_transcript(monkeypatch, text):
    original = NativeVoiceTurn.iter_deltas

    async def with_final(turn, **kwargs):
        async for delta in original(turn, **kwargs):
            yield delta
        turn.transcript = text

    monkeypatch.setattr(NativeVoiceTurn, "iter_deltas", with_final)


@pytest.mark.parametrize("first", ["", "这是什么", _QUERY])
@pytest.mark.parametrize("draft", ["", _DRAFT])
def test_late_or_corrected_native_transcript_gets_its_own_answer(monkeypatch, first, draft):
    _late_transcript(monkeypatch, _OTHER)

    async def run():
        async with _native_live(monkeypatch, [_peer(first)], client=_client(monkeypatch)) as (a, client, mic, _):
            provider = a._slow_provider = _FailOnce(draft)
            await _speak(a, mic)
            assert len(provider.calls) == provider.closed == (2 if first == _QUERY else 1)
            assert _OTHER in provider.calls[-1][0][-1].content
            if first == _QUERY:
                assert _output(client)[-2:] == [_text(_FINISHED, final=False), _text(_FINISHED)]
            elif draft:
                assert _output(client) == [_text(_DRAFT, final=False), _INTERRUPTED]
                assert not a.context.dialogue_history
            else:
                assert _output(client) == [_text(_FAST)]

    asyncio.run(run())


@pytest.mark.parametrize("draft", ["", _DRAFT])
def test_corrected_transcript_fails_before_first_delta(monkeypatch, draft):
    _late_transcript(monkeypatch, _OTHER)

    async def run():
        async with _native_live(monkeypatch, [_peer()], client=_client(monkeypatch)) as (a, client, mic, _):
            first, second = _FailOnce(draft), _FailOnce()
            providers = iter([first, second])
            monkeypatch.setattr(a, "_resolve_slow_brain", lambda: next(providers))
            await _speak(a, mic)
            for provider, query in ((first, _QUERY), (second, _OTHER)):
                assert len(provider.calls) == provider.closed == 1
                assert query in provider.calls[0][0][-1].content
            if draft:
                assert _output(client) == [_text(_DRAFT, final=False), _INTERRUPTED]
                assert not a.context.dialogue_history
                assert not a.s.coordinator.store.list_events(kinds=("assistant_reply",))
            else:
                assert _output(client) == [_text(_FAST)]

    asyncio.run(run())


def _interrupt(agent, reason):
    if reason == "frame_held":
        agent.s.note_frames_held("secure")
    elif reason == "scope_changed":
        agent.s.display = 7
    elif reason == "stop":
        agent.cancel_tools()
    elif reason == "revoke":
        agent.revoke_memory()
    elif reason == "takeover":
        agent.record_takeover("input")
        agent.cancel_tools()
    elif reason == "cancel":
        raise asyncio.CancelledError


@pytest.mark.parametrize("reason", [*_BLOCKED, "cancel", "takeover"])
@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("draft", ["", _DRAFT])
def test_blocked_native_longform_retires_only_its_prediction(monkeypatch, reason, late, draft):
    if late:
        _late_transcript(monkeypatch, _QUERY)

    async def run():
        peer = _peer("" if late else _QUERY)
        async with _native_live(monkeypatch, [peer], client=_client(monkeypatch)) as (a, client, mic, _):
            abort = AsyncMock(wraps=a.native_vad.abort_turn)
            discard = AsyncMock(wraps=a.adapter.discard_native_output)
            monkeypatch.setattr(a.native_vad, "abort_turn", abort)
            monkeypatch.setattr(a.adapter, "discard_native_output", discard)
            provider = a._slow_provider = _FailOnce(draft, before_failure=lambda: _interrupt(a, reason))
            await _speak(a, mic)
            assert len(provider.calls) == provider.closed == 1
            assert (abort.await_count, discard.await_count) == ((0, 1) if late else (1, 0))
            expected = [_text(_DRAFT, final=False)] if draft else []
            if not draft and reason in _BLOCKED:
                expected.append(_text(_BLOCKED[reason]["voice"]))
            assert _output(client) == expected
            assert not a.context.dialogue_history

    asyncio.run(run())


@pytest.mark.parametrize("late", [False, True])
def test_a_replacement_socket_never_receives_a_discard_or_a_late_notice(monkeypatch, late):
    if late:
        _late_transcript(monkeypatch, _QUERY)

    async def run():
        old, new = _peer("" if late else _QUERY), _peer()
        async with _native_live(monkeypatch, [old], client=_client(monkeypatch)) as (a, client, mic, _):
            a._slow_provider = _FailOnce(_DRAFT, before_failure=lambda: setattr(a.adapter, "_ws", new))
            await _speak(a, mic)
            assert _output(client) == [_text(_DRAFT, final=False)]
            assert a.adapter._ws is new and not new.sent and not new.closed

    asyncio.run(run())


@pytest.mark.parametrize("replace", [False, True])
def test_failed_output_discard_retires_the_dirty_socket_only(monkeypatch, replace):
    async def run():
        old, new = _peer(), _peer()
        async with _native_live(monkeypatch, [old], client=_client(monkeypatch)) as (a, client, mic, _):
            a._slow_provider = _FailOnce(_DRAFT)

            async def failed_discard(ids):
                if replace:
                    a.adapter._ws = new
                raise OSError("synthetic")

            monkeypatch.setattr(a.adapter, "discard_native_output", failed_discard)
            await _speak(a, mic)
            assert _output(client) == [_text(_DRAFT, final=False)] + ([] if replace else [_INTERRUPTED])
            if replace:
                assert a.adapter._ws is new and not new.closed
            else:
                assert a.adapter._ws is None and old.closed

    asyncio.run(run())


@pytest.mark.parametrize("reason", ["cancel", "stop", "revoke", "scope"])
@pytest.mark.parametrize("late", [False, True])
def test_visible_draft_is_silent_after_interrupt(monkeypatch, reason, late):
    if late:
        _late_transcript(monkeypatch, _QUERY)

    async def run():
        peer = _peer("" if late else _QUERY)
        async with _native_live(monkeypatch, [peer], client=_client(monkeypatch)) as (a, client, mic, _):

            def interrupt():
                if reason == "cancel":
                    raise asyncio.CancelledError
                if reason == "stop":
                    a.cancel_tools()
                if reason == "revoke":
                    a.revoke_memory()
                if reason == "scope":
                    a.s.display = 7

            provider = a._slow_provider = _FailOnce(_DRAFT, before_failure=interrupt)
            await _speak(a, mic)
            assert len(provider.calls) == provider.closed == 1
            assert _output(client) == [_text(_DRAFT, final=False)]
            assert not a.context.dialogue_history

    asyncio.run(run())


@pytest.mark.parametrize("draft", ["", _DRAFT])
@pytest.mark.parametrize("query", [_QUERY, _QUERY + "，不要操作"])
def test_final_stop_takes_precedence_over_a_failed_draft(monkeypatch, draft, query):
    _late_transcript(monkeypatch, "停止")

    async def run():
        peer = _peer(query, reply="type unwanted\n")
        async with _native_live(monkeypatch, [peer], client=_client(monkeypatch)) as (a, client, mic, _):
            provider = a._slow_provider = _FailOnce(draft)
            await _speak(a, mic)
            assert len(provider.calls) == provider.closed == 1
            expected = [_text(_DRAFT, final=False)] if draft else []
            assert _output(client) == [*expected, _text("已停止")]

    asyncio.run(run())


@pytest.mark.parametrize("late", [False, True])
def test_cancellation_while_discarding_native_answer_does_not_emit_notice(monkeypatch, late):
    if late:
        _late_transcript(monkeypatch, _QUERY)

    async def run():
        peer = _peer("" if late else _QUERY)
        async with _native_live(monkeypatch, [peer], client=_client(monkeypatch)) as (a, client, mic, _):
            provider = a._slow_provider = _FailOnce(_DRAFT)
            discarded = []

            async def discard(ids):
                discarded.extend(ids)
                a.cancel_tools()

            monkeypatch.setattr(a.adapter, "discard_native_output", discard)
            await _speak(a, mic)
            assert discarded
            assert len(provider.calls) == provider.closed == 1
            assert _output(client) == [_text(_DRAFT, final=False)]
            assert not a.context.dialogue_history

    asyncio.run(run())


def test_no_provider_at_entry_allows_a_late_request(monkeypatch):
    async def run():
        async with _native_live(monkeypatch, [_peer()], client=_client(monkeypatch)) as (a, client, mic, _):
            provider = _FailOnce(_FINISHED, failure=None)
            choices = iter([None, provider])
            monkeypatch.setattr(a, "_resolve_slow_brain", lambda: next(choices))
            await _speak(a, mic)
            assert len(provider.calls) == provider.closed == 1
            assert _output(client) == [_text(_FINISHED, final=False), _text(_FINISHED)]

    asyncio.run(run())


def test_option_is_not_a_new_longform_request(monkeypatch):
    async def run():
        async with _native_live(monkeypatch, [_peer()], client=_client(monkeypatch)) as (a, client, mic, _):
            a._pending_ask_options = [_QUERY, _OTHER]
            provider = a._slow_provider = _FailOnce(_DRAFT)
            await _speak(a, mic)
            assert not provider.calls
            assert not client.commands

    asyncio.run(run())


def test_draft_with_prior_context_never_submits_an_extra_view_or_command(monkeypatch):
    async def run():
        peer = _peer("根据上一个任务，帮我写一个600字的总结", reply="type unwanted\n")
        async with _native_live(monkeypatch, [peer], client=_client(monkeypatch)) as (a, client, mic, _):
            a.s.state = {"frontmost_app": "Mail", "ax_focus": {"role": "AXTextArea", "title": "正文"}}
            provider = a._slow_provider = _FailOnce(_DRAFT)
            await _speak(a, mic)
            assert len(provider.calls) == provider.closed == 1
            assert _output(client) == [_text(_DRAFT, final=False), _INTERRUPTED]
            assert not any(e["type"] == "response.create" for e in peer.sent)

    asyncio.run(run())


def test_synchronous_stream_failure_uses_the_existing_short_answer(monkeypatch):
    async def run():
        async with _native_live(monkeypatch, [_peer()], client=_client(monkeypatch)) as (a, client, mic, _):
            calls = []

            def fail(messages, **kwargs):
                calls.append(len(kwargs["images"]))
                raise ProviderError("synthetic")

            provider = a._slow_provider = _FailOnce()
            monkeypatch.setattr(provider, "stream", fail)
            await _speak(a, mic)
            assert len(calls) == 1
            assert _output(client) == [_text(_FAST)]

    asyncio.run(run())


def test_muting_a_running_turn_does_not_cancel_its_interruption_notice(monkeypatch):
    async def run():
        async with _native_live(monkeypatch, [_peer()], client=_client(monkeypatch)) as (a, client, mic, _):
            provider = a._slow_provider = _FailOnce(_DRAFT, before_failure=a.pause_audio)
            await _speak(a, mic)
            assert len(provider.calls) == provider.closed == 1
            assert a.audio_paused
            assert _output(client) == [_text(_DRAFT, final=False), _INTERRUPTED]

    asyncio.run(run())


@asynccontextmanager
async def _scripted_turn(monkeypatch, provider, *, platform="macos"):
    monkeypatch.delenv("STARDIVE_SLOW_BRAIN", raising=False)
    brain_host.as_brain_host(monkeypatch, platform)
    ws = _RecordingWS()
    s = Session(Config(stt="none", provider="fake:scripted"), ws)
    ws.session = s
    s.owner = True
    s.platform, s.capture_mode = platform, "screen"
    s.ring.push(_frame())
    fast = _ScriptedFastAdapter([(f"done {_FAST}\n", "")])
    agent = QwenDirectLiveAgent(s, adapter=fast, slow_provider=provider, db_path=":memory:")
    await agent.start()
    try:
        yield agent, ws, fast
    finally:
        await agent.close()
        await s.close()


@pytest.mark.parametrize("platform", ["macos", "windows"])
@pytest.mark.parametrize("reason", [*_BLOCKED, "stop", "revoke", "takeover", "cancel"])
@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("draft", ["", _DRAFT])
def test_interrupt_before_fallback_retires_audio_and_reports_only_the_original_request(
    monkeypatch, platform, reason, typed, draft
):
    async def run():
        provider = _FailOnce(draft, before_failure=lambda: _interrupt(a, reason))
        async with _scripted_turn(monkeypatch, provider, platform=platform) as (a, ws, fast):
            retire = AsyncMock(wraps=a._retire_prestreamed_audio)
            monkeypatch.setattr(a, "_retire_prestreamed_audio", retire)
            turn = (
                a.run_text_once(_QUERY)
                if typed
                else a._run_utterance(VOICE, local_transcript=_QUERY, prestreamed_audio=True)
            )
            if reason == "cancel":
                with pytest.raises(asyncio.CancelledError):
                    await turn
            else:
                await turn
            assert len(provider.calls) == provider.closed == 1
            assert retire.await_count == (0 if typed else 1)
            expected = [_text(_DRAFT, final=False)] if draft and not typed else []
            if not expected and reason in _BLOCKED:
                notice = _BLOCKED[reason]
                expected.append(("say", {"text": notice["text"]}) if typed else _text(notice["voice"]))
                assert a.stats["last_error"] == reason
            assert [
                (m["type"], m["data"])
                for m in ws.messages
                if m["type"] in {"say", "live.transcript", "error", "computer.commands"}
            ] == expected
            assert not fast.calls and not a.context.dialogue_history

    asyncio.run(run())


@pytest.mark.parametrize("replace", ["task", "agent", "adapter", "job", "live"])
def test_old_text_turn_does_not_notify_or_close_a_replacement(monkeypatch, replace):
    async def run():
        next_adapter = _ScriptedFastAdapter([])
        next_adapter.close = AsyncMock()
        release = asyncio.Event()
        next_task = asyncio.create_task(release.wait())

        def replace_turn():
            a.s.note_frames_held("secure")
            if replace == "task":
                a._active_turn = next_task
            elif replace == "agent":
                a.s._qwen_text_agent = None
            elif replace == "job":
                a.s.job = next_task
            elif replace == "live":
                a.s.live = object()
            else:
                a.adapter = next_adapter

        async with _scripted_turn(monkeypatch, _FailOnce(before_failure=replace_turn)) as (a, ws, fast):
            a.s._qwen_text_agent = a
            try:
                await a.run_text_once(_QUERY)
                assert not fast.calls and not ws.replies()
                assert not next_adapter.close.await_count
                if replace == "task":
                    assert a._active_turn is next_task and a._busy
            finally:
                a.s._qwen_text_agent = None
                a.s.live = a.s.job = None
                release.set()
                await next_task

    asyncio.run(run())


@pytest.mark.parametrize("when", ["before_reject", "while_closing", "stop_while_closing"])
def test_longform_rechecks_ownership_after_closing_the_blocked_text_socket(monkeypatch, when):
    async def run():
        old, new = _peer(), _peer()
        monkeypatch.setattr(qwen_realtime, "ws_connect", AsyncMock(return_value=old))
        adapter = qwen_realtime.QwenRealtimeAdapter("offline")

        def block():
            a.s.note_frames_held("secure")
            if when == "before_reject":
                adapter._ws = new

        async def on_close(*args, **kwargs):
            if when == "while_closing":
                adapter._ws = new
            elif when == "stop_while_closing":
                a.cancel_tools()

        monkeypatch.setattr(old, "close", on_close)
        async with _scripted_turn(monkeypatch, _FailOnce(before_failure=block)) as (a, ws, _):
            a.adapter = adapter
            await a.run_text_once(_QUERY)
            assert not ws.replies()
            if when != "stop_while_closing":
                assert adapter._ws is new and not new.closed and not new.sent

    asyncio.run(run())


@pytest.mark.parametrize("replace", [False, True])
def test_failed_prestream_clear_cannot_leave_dirty_audio_or_close_a_new_socket(monkeypatch, replace):
    async def run():
        old, new = _peer(), _peer()
        adapter = qwen_realtime.QwenRealtimeAdapter("offline")
        adapter._ws = old

        async def fail_clear():
            if replace:
                adapter._ws = new
            raise OSError("synthetic")

        monkeypatch.setattr(adapter, "clear_live_audio", fail_clear)
        async with _scripted_turn(monkeypatch, _FailOnce(_DRAFT)) as (a, ws, _):
            a.adapter = adapter
            await a._run_utterance(VOICE, local_transcript=_QUERY, prestreamed_audio=True)
            assert not ws.replies()
            if replace:
                assert adapter._ws is new and not new.closed and not new.sent
            else:
                assert adapter._ws is None and old.closed

    asyncio.run(run())


def test_the_existing_short_text_fallback_can_open_and_close_its_own_socket(monkeypatch):
    async def run():
        old, fallback = _peer(), _peer()
        monkeypatch.setattr(qwen_realtime, "ws_connect", AsyncMock(return_value=old))
        adapter = qwen_realtime.QwenRealtimeAdapter("offline")

        async def stream(**kwargs):
            await adapter.retire_socket()
            adapter._ws = fallback
            yield f"done {_FAST}\n"

        monkeypatch.setattr(adapter, "stream_turn", stream)
        async with _scripted_turn(monkeypatch, _FailOnce()) as (a, ws, _):
            a.adapter = adapter
            await a.run_text_once(_QUERY)
            assert ws.replies() == [_FAST]
            assert adapter._ws is None and old.closed and fallback.closed

    asyncio.run(run())


@pytest.mark.parametrize("typed", [False, True])
def test_only_fragments_sent_to_the_client_count_as_a_visible_draft(monkeypatch, tmp_path, typed):
    monkeypatch.delenv("STARDIVE_SLOW_BRAIN", raising=False)

    async def run():
        ws = _RecordingWS()
        s = Session(Config(data_dir=str(tmp_path), stt="none", provider="fake:scripted"), ws)
        ws.session = s
        s.owner = True
        s.platform, s.capture_mode = "macos", "screen"
        s.ring.push(_frame())
        fast = _ScriptedFastAdapter([(f"done {_FAST}\n", "")])
        provider = _FailOnce(_DRAFT, TimeoutError)
        agent = QwenDirectLiveAgent(s, adapter=fast, slow_provider=provider)
        await agent.start()
        try:
            if typed:
                await agent.run_text_once(_QUERY)
                assert len(fast.calls) == 1
                assert ws.replies() == [_FAST]
                assert not any(m["type"] == "live.transcript" for m in ws.messages)
            else:
                await agent._run_utterance(VOICE, local_transcript=_QUERY, prestreamed_audio=True)
                assert not fast.calls
                assert not ws.replies()
                assert [m["data"] for m in ws.messages if m["type"] == "live.transcript"] == [
                    _CASES["draft"],
                    _CASES["interruption"],
                ]
            assert len(provider.calls) == provider.closed == 1
            assert not any(m["type"] in {"error", "computer.commands"} for m in ws.messages)
        finally:
            await agent.close()
            await s.close()

    asyncio.run(run())
