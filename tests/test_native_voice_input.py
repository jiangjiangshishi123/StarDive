"""Current-turn attribution for ordinary native voice inputs. All events are synthetic."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

import brain_host
from test_qwen_native_vad import VOICE, _native_live, _NativeVadPeer, _RecordingClient, _until

_CONTRACT = json.loads(
    (Path(__file__).parents[1] / "protocol/client-contract/native_voice_input_cases.json").read_text(encoding="utf-8")
)
_QUESTION = _CONTRACT["question"]
_CLICK = "click 500 500"
_TYPE = "type 苹果"
_ACTIONS = [("macos", "drive", _CLICK, "click 320 200"), ("windows", "background", _TYPE, 'type "苹果"')]
_ASR = "conversation.item.input_audio_transcription."


class _SpeechPeer(_NativeVadPeer):
    """Change only the order and attribution of a normal peer's native events."""

    def _emit_vad_completion(self, spec):
        case = spec["case"]
        text = "请在练习框中输入苹果" if _TYPE in spec["reply"] else "请点击中间的按钮"
        if case == "readonly_after_done":
            text = "只看屏幕，不要操作，解释一下"
        super()._emit_vad_completion({**spec, "transcript": text})
        events = [json.loads(self.inbox.get_nowait()) for _ in range(self.inbox.qsize())]
        preview = next(e for e in events if e["type"] == _ASR + "delta")
        final = next(e for e in events if e["type"] == _ASR + "completed")
        commit = next(e for e in events if e["type"] == "input_audio_buffer.committed")
        if case in ("veto_rewritten", "veto_replaced_final", "sensitive_rewritten"):
            preview.update(text="请替我付款" if case == "sensitive_rewritten" else "不要操作", stash="")
            if case != "veto_replaced_final":
                events.insert(events.index(final), {**preview, "text": text})
        elif case == "partial":
            preview.update(text="请", stash="")
        elif case != "preview":
            events.remove(preview)
        if case in ("missing", "preview", "partial", "off", "rejected"):
            events.remove(final)
        elif case == "failed":
            final.update(type=_ASR + "failed", transcript="")
        elif case == "blank":
            final["transcript"] = "  "
        elif case == "malformed":
            final["transcript"] = [text]
        elif case == "missing_after_done":
            events.remove(final)
            final.pop("item_id")
            events.append(final)
        elif case in ("veto_rewritten", "veto_replaced_final", "sensitive_rewritten"):
            pass
        elif case in ("sensitive_missing_id", "readonly_missing_id"):
            final["transcript"] = "请替我付款" if case == "sensitive_missing_id" else "只看屏幕，不要操作，解释一下"
            final.pop("item_id")
        elif case == "unidentified":
            final.pop("item_id")
        elif case in ("blank_id", "numeric_id"):
            final["item_id"] = commit["item_id"] = "  " if case == "blank_id" else 1
        elif case == "other_item":
            final["item_id"] = "earlier"
        elif case == "uncommitted":
            events.remove(commit)
        elif case == "two_items":
            events.insert(events.index(final), {**commit, "item_id": "another"})
        elif case == "precommit":
            events.remove(final)
            events.insert(events.index(commit), final)
        elif case == "conflicting_completion":
            events.insert(events.index(final), {**final, "transcript": "不要操作"})
        elif case == "other_response":
            next(e for e in events if e["type"] == "response.created")["response"] = {"id": "r1"}
            next(e for e in events if e["type"] == "response.text.delta")["response_id"] = "r2"
        elif case == "second_onset":
            events.insert(events.index(final) + 1, {"type": "input_audio_buffer.speech_started"})
        elif case == "current_response":
            next(e for e in events if e["type"] == "response.created")["response"] = {"id": "r1"}
            next(e for e in events if e["type"] == "response.text.delta")["response_id"] = "r1"
        elif case.endswith("_after_done"):
            events.remove(final)
            if case == "another_commit_after_done":
                events.append({**commit, "item_id": "another"})
            elif case == "another_response_after_done":
                events[-1]["response"]["id"] = "r1"
                events.append({"type": "response.created", "response": {"id": "r2"}})
            events.append(final)
        else:
            assert case == "current"
        for event in events:
            self.inbox.put_nowait(json.dumps(event))


def _prediction(case, action):
    return {"case": case, "reply": f"{action}\ndone 已操作\n"}


def _questions(client):
    return [e["data"] for e in client.all_events if e["type"] == _QUESTION["type"]]


async def _speak(agent, mic, turn=1):
    await mic.feed(12, VOICE)
    await _until(lambda: agent.stats["turns"] == turn and agent.turn is not None and agent.turn.done())
    await agent.turn


@pytest.mark.parametrize("platform,mode,action,wire", _ACTIONS)
@pytest.mark.parametrize("case", _CONTRACT["cases"], ids=lambda c: c["id"])
def test_ordinary_native_input(monkeypatch, platform, mode, action, wire, case):
    async def run():
        brain_host.as_brain_host(monkeypatch, platform)
        client = _RecordingClient()
        client.session.platform, client.session.mode = platform, mode
        state = case["id"]
        peer = _SpeechPeer(
            vad_replies=[_prediction(state, action)],
            reject_transcription=state == "rejected",
            manual_replies=["done 已结束\n"],
        )
        async with _native_live(monkeypatch, [peer], client=client) as (agent, _, mic, dial):
            agent.native_vad.enable_transcription = state != "off"
            read = AsyncMock(wraps=agent.adapter.read_native_vad_turn)
            monkeypatch.setattr(agent.adapter, "read_native_vad_turn", read)
            trace = []
            monkeypatch.setattr(agent, "_trace", lambda kind, **fields: trace.append((kind, fields)))
            await _speak(agent, mic)
            assert dial.await_count == read.await_count == 1
            assert read.await_args.kwargs.get("wait_for_transcript_s", 0) == (0 if state == "off" else 0.30)
            assert not client.session.pending and not client.session.acting
            counts = agent.native_input_counts
            if state in ("off", "rejected"):
                assert not counts
            elif case["expect"] == "readonly" or (case["expect"] == "ask" and state not in ("preview", "partial")):
                assert counts == {"restricted": 1}
            else:
                assert counts["ordinary"] == 1
                assert counts["would_repeat"] == int(
                    state not in ("current", "current_response", "precommit", "current_after_done")
                )
                reason = {
                    "current": "no_response_id",
                    "missing": "tail_expired",
                    "preview": "preview",
                    "partial": "preview",
                    "failed": "failed",
                    "unidentified": "missing_item_id",
                    "current_after_done": "final_in_tail",
                    "other_item": "filtered_item",
                    "second_onset": "repeated_onset",
                    "other_response": "response_conflict",
                    "uncommitted": "missing_commit",
                    "two_items": "item_conflict",
                }.get(state)
                if reason:
                    assert counts[reason] == 1
            if case["expect"] == "dispatch":
                assert client.commands == [wire]
            elif case["expect"] == "readonly":
                assert not client.commands and agent.stats["readonly_blocks"] == 1
            else:
                assert not client.commands and not agent.stats["commands_dispatched"]
                assert _questions(client) == [_QUESTION["data"]]
                assert [fields["status"] for kind, fields in trace if kind == "turn_end"] == ["asked"]
                assert not agent.context.dialogue_history
                assert not agent._pending_confirm and not agent._pending_ask_options
                assert not any(e["type"] in ("confirm.request", "frame.request", "ax.query") for e in client.all_events)
                assert not any(e["type"] == "response.create" for e in peer.sent)
                assert sum(e["type"] == "input_image_buffer.append" for e in peer.sent) <= 1

    asyncio.run(run())


@pytest.mark.parametrize("action", [_CLICK, _TYPE])
@pytest.mark.parametrize("initial_frame", [True, False])
def test_missing_final_stops_before_frame_recovery_or_roi(monkeypatch, action, initial_frame):
    async def run():
        peer = _SpeechPeer(vad_replies=[_prediction("missing", action)], manual_replies=["done 误补做\n"])
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, _):
            agent._mark_recent_sensitive("spend")
            client.session.capabilities.update({"frame.inspect", "frame.inspect.region", "ax.query"})
            frame = client.session.ring.newest()
            frame.meta.update(display=1, region=[0, 0, 2560, 1440], scale=1.0, meta_received=True)
            if not initial_frame:
                monkeypatch.setattr(agent.adapter, "push_native_vad_image", AsyncMock(return_value=False))
            await _speak(agent, mic)
            assert not client.commands and _questions(client) == [_QUESTION["data"]]
            assert not any(e["type"] == "response.create" for e in peer.sent)
            assert sum(e["type"] == "input_image_buffer.append" for e in peer.sent) == int(initial_frame)
            assert not any(e["type"] in ("frame.request", "ax.query") for e in client.all_events)

    asyncio.run(run())


@pytest.mark.parametrize("action", [_CLICK, _TYPE])
def test_followup_cannot_lose_voice_requirement(monkeypatch, action):
    async def run():
        peer = _SpeechPeer(
            vad_replies=[{"case": "missing", "reply": "inspect\n"}],
            manual_replies=[f"{action}\ndone 误补做\n", "done 不应追问模型\n"],
        )
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, _):
            agent._mark_recent_sensitive("spend")
            await _speak(agent, mic)
            assert not client.commands and _questions(client) == [_QUESTION["data"]]
            assert sum(e["type"] == "response.create" for e in peer.sent) == 1
            assert sum(e["type"] == "input_image_buffer.append" for e in peer.sent) <= 2

    asyncio.run(run())


@pytest.mark.parametrize("action", [_CLICK, _TYPE])
def test_atomic_batch_is_checked_before_its_first_action(monkeypatch, action):
    async def run():
        peer = _SpeechPeer(vad_replies=[_prediction("failed", f"combo\nkey Tab\n{action}\nend")])
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, _):
            agent._mark_recent_sensitive("spend")
            await _speak(agent, mic)
            assert not client.commands and _questions(client) == [_QUESTION["data"]]

    asyncio.run(run())


@pytest.mark.parametrize("action", [_CLICK, _TYPE])
def test_expired_transcript_cannot_authorize_or_resume_another_turn(monkeypatch, action):
    async def run():
        peer = _SpeechPeer(vad_replies=[_prediction(k, action) for k in ("missing", "missing", "current")])
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, dial):
            agent._mark_recent_sensitive("spend")
            await _speak(agent, mic)
            # A final arriving only after the existing reader returned stays on the
            # same socket. Its predecessor must not resume or lend it to turn two.
            peer.inbox.put_nowait(
                json.dumps({"type": _ASR + "completed", "item_id": "vad_audio_1", "transcript": "请点击中间"})
            )
            peer._vad_triggered = False
            await _speak(agent, mic, 2)
            assert not client.commands and _questions(client) == [_QUESTION["data"]] * 2
            assert not any(e["type"] == "response.create" for e in peer.sent)
            peer._vad_triggered = False
            await _speak(agent, mic, 3)
            assert len(client.commands) == 1 and dial.await_count == 1

    asyncio.run(run())


@pytest.mark.parametrize("scope", ["input", "escape", "stop"])
def test_stop_during_transcript_tail_is_final(monkeypatch, scope):
    async def run():
        tail = asyncio.Event()

        class _TailPeer(_SpeechPeer):
            async def recv(self):
                if self._vad_triggered and self.inbox.empty():
                    tail.set()
                return await super().recv()

        peer = _TailPeer(vad_replies=[_prediction("missing", _CLICK)])
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, _):
            await mic.feed(12, VOICE)
            await tail.wait()
            if scope == "stop":
                await client.session.receive(json.dumps({"type": "live.stop", "data": {"keep_task": False}}))
            else:
                await agent.takeover(scope)
            await _until(lambda: not agent._busy)
            assert not client.commands and _QUESTION["data"] not in _questions(client)
            assert not any(e["type"] == "response.create" for e in peer.sent)

    asyncio.run(run())


@pytest.mark.parametrize(
    "action,commands,draws",
    [
        ("", [], 0),
        ("draw_box 100 100 200 80 标记", [], 1),
        ("combo\nkey Tab\nend", ["press tab"], 0),
        ("right_click 500 500", ["click 320 200 right"], 0),
        ("double_click 500 500", ["double 320 200"], 0),
    ],
)
def test_missing_final_does_not_expand_to_other_actions(monkeypatch, action, commands, draws):
    async def run():
        peer = _SpeechPeer(vad_replies=[{"case": "failed", "reply": f"{action}\ndone 页面标题\n"}])
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, _):
            await _speak(agent, mic)
            assert client.commands == commands and agent.stats["draws_emitted"] == draws
            assert _QUESTION["data"] not in _questions(client)
            if not commands:
                assert client.answers == ["页面标题"]

    asyncio.run(run())


def test_explicit_disabled_ack_preserves_pure_audio_without_extra_handshake(monkeypatch):
    class _NoAsrPeer(_NativeVadPeer):
        async def recv(self):
            event = json.loads(await super().recv())
            if event["type"] == "session.updated":
                event["session"]["input_audio_transcription"] = None
            return json.dumps(event)

    async def run():
        peer = _NoAsrPeer(vad_replies=[{"reply": _CLICK + "\n"}])
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, _):
            await _speak(agent, mic)
            assert client.commands == ["click 320 200"]
            assert (
                sum(e["type"] == "session.update" and e["session"]["turn_detection"] is not None for e in peer.sent)
                == 1
            )

    asyncio.run(run())


def test_reused_committed_audio_id_does_not_count_on_a_warm_socket(monkeypatch):
    async def run():
        peer = _SpeechPeer(
            vad_replies=[{"case": "current", "reply": "done 页面标题\n"}, _prediction("current", _CLICK)]
        )
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, dial):
            await _speak(agent, mic)
            peer._vad_triggered = False
            peer._item_seq = 0
            agent._mark_recent_sensitive("spend")
            await _speak(agent, mic, 2)
            assert dial.await_count == 1
            assert not client.commands and _questions(client)[-1] == _QUESTION["data"]

    asyncio.run(run())


@pytest.mark.parametrize("action", [_CLICK, _TYPE])
def test_disconnect_during_transcript_tail_never_reopens_for_input(monkeypatch, action):
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    class _DropPeer(_SpeechPeer):
        async def recv(self):
            if self._vad_triggered and self.inbox.empty():
                raise ConnectionClosedError(Close(4503, "closed"), None, None)
            return await super().recv()

    async def run():
        peer = _DropPeer(vad_replies=[_prediction("missing", action)])
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, dial):
            agent._mark_recent_sensitive("spend")
            await _speak(agent, mic)
            assert not client.commands and _questions(client) == [_QUESTION["data"]]
            assert dial.await_count == 1 and agent.adapter._ws is None

    asyncio.run(run())


@pytest.mark.parametrize("action", [_CLICK, _TYPE])
def test_muting_preserves_the_question_without_replaying_input(monkeypatch, action):
    from test_voice_pause_decoupled_task import _until_retired

    async def run():
        peer = _SpeechPeer(vad_replies=[{**_prediction("missing", action), "trigger_on_silence_bytes": 6400}])
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, dial):
            agent._mark_recent_sensitive("spend")
            await mic.feed(15, VOICE)
            await client.session.receive(json.dumps({"type": "live.stop", "data": {"keep_task": True}}))
            await _until_retired(client)
            assert dial.await_count == 1 and not client.commands
            assert _questions(client) == [_QUESTION["data"]]
            assert client.states[-1]["task_active"] is False
            assert not any(e["type"] == "response.create" for e in peer.sent)

    asyncio.run(run())


@pytest.mark.parametrize("approve", [False, True])
def test_existing_voice_confirmation_remains_bound_to_its_pending_command(monkeypatch, approve):
    from freefall.live.qwen_direct import _PendingConfirm
    from freefall.stardive.dsl import parse_dsl_line

    async def run():
        peer = _NativeVadPeer(vad_replies=[{"reply": "confirm_allow\n", "transcript": "允许" if approve else "取消"}])
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, _):
            agent._pending_confirm = _PendingConfirm(
                token="confirm-synthetic",
                summary="点击按钮",
                cmd=parse_dsl_line(_CLICK),
                line="click 320 200",
                mode="drive",
                sensitive_intent=True,
                goal_text="点击按钮",
                created_at=0.0,
            )
            await _speak(agent, mic)
            assert agent._pending_confirm is None
            assert _QUESTION["data"] not in _questions(client)
            entries = [cmd for e in client.all_events if e["type"] == "computer.commands" for cmd in e["data"]["cmds"]]
            assert [cmd.get("confirm_token") for cmd in entries] == (["confirm-synthetic"] if approve else [])

    asyncio.run(run())


def test_detached_socket_cannot_supply_an_action_to_its_successor(monkeypatch):
    async def run():
        successor = _NativeVadPeer()
        peer = _SpeechPeer(vad_replies=[_prediction("current", _CLICK)])
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, _):
            read = peer.recv

            async def detach():
                raw = await read()
                if json.loads(raw)["type"] == _ASR + "completed":
                    agent.adapter._ws = successor
                return raw

            monkeypatch.setattr(peer, "recv", detach)
            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn is not None and agent.turn.done())
            assert not client.commands and not client.answers
            assert not successor.sent and not successor.closed

    asyncio.run(run())


@pytest.mark.parametrize("verb", [_CLICK, _TYPE])
def test_ordinary_combo_runs_existing_guards_and_records_one_vote(monkeypatch, verb):
    async def run():
        peer = _SpeechPeer(vad_replies=[_prediction("failed", f"combo\nkey Tab\n{verb}\nend")])
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, _):
            await _speak(agent, mic)
            # Existing batch protection halts after Tab changes the surface.
            assert client.commands == ["press tab"] and _QUESTION["data"] not in _questions(client)
            assert agent.native_input_counts["ordinary"] == agent.native_input_counts["would_repeat"] == 1

    asyncio.run(run())


def test_later_restricted_input_rechecks_even_after_an_ordinary_shadow_sample():
    from collections import Counter

    from freefall.stardive.dsl import parse_dsl_line
    from freefall.stardive.native_transcript import NativeInputTranscript

    voice = NativeInputTranscript()
    counts = Counter()
    assert not voice.should_ask(parse_dsl_line("inspect"), restricted=False, counts=counts)
    assert not counts
    assert not voice.should_ask(parse_dsl_line(_CLICK), restricted=False, counts=counts)
    assert not voice.should_ask(parse_dsl_line(_TYPE), restricted=False, counts=counts)
    assert voice.should_ask(parse_dsl_line(_TYPE), restricted=True, counts=counts)
    assert counts == {"ordinary": 1, "would_repeat": 1, "missing_commit": 1, "no_final": 1, "no_response_id": 1}


def test_growing_quoted_preview_uses_complete_text_without_rescanning_prefixes(monkeypatch):
    class _Growth(_NativeVadPeer):
        def _emit_vad_completion(self, spec):
            super()._emit_vad_completion(spec)
            items = [json.loads(self.inbox.get_nowait()) for _ in range(self.inbox.qsize())]
            for item in items:
                if item["type"] == _ASR + "delta":
                    for i in range(1, len(spec["transcript"])):
                        preview = dict(item, text=spec["transcript"][:i], stash="")
                        self.inbox.put_nowait(json.dumps(preview))
                else:
                    self.inbox.put_nowait(json.dumps(item))

    async def run():
        peer = _Growth(vad_replies=[{"reply": _TYPE + "\ndone 好\n", "transcript": "请先输入“测试一下，不要操作”。"}])
        async with _native_live(monkeypatch, [peer]) as (agent, client, mic, _):
            from unittest.mock import Mock

            classify = Mock(wraps=agent._restricted_voice_input)
            monkeypatch.setattr(agent, "_restricted_voice_input", classify)
            await _speak(agent, mic)
            classify.assert_not_called()
            assert client.commands == ['type "苹果"']
            assert agent.native_input_counts["ordinary"] == 1
            assert agent.native_input_counts["would_repeat"] == 0

    asyncio.run(run())
