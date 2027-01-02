"""Same-session follow-ups to a lost Live receipt. Only in-memory peers and synthetic frames."""

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

import brain_host
import pytest
from jsonschema import Draft202012Validator

from freefall.live.qwen_direct import QwenDirectLiveAgent
from freefall.server.session import HEADER
from test_qwen_live_text_input import _jpeg, _make_session, _send, _StubAdapter

_ROOT = Path(__file__).resolve().parents[1] / "protocol"
_CASES = json.loads((_ROOT / "client-contract/uncertain_input_cases.json").read_text(encoding="utf-8"))
_VALIDATOR = Draft202012Validator(json.loads((_ROOT / "freefall-protocol.v1.json").read_text(encoding="utf-8")))
_CLICK = "click 500 500\n"
_TYPE = "type 苹果\n"


def _commands(ws):
    return [cmd for event in ws.messages if event["type"] == "computer.commands" for cmd in event["data"]["cmds"]]


def _assert_question(events, *, voice):
    expected = _CASES["questions"][int(voice)]
    assert [e["data"]["label"] for e in events if e["type"] == "computer.label.updated"] == ["Working", "Listening"]
    (question,) = [e for e in events if e["type"] not in ("computer.label.updated", "live.activity")]
    _VALIDATOR.validate(expected)
    _VALIDATOR.validate(question)
    assert question["type"] == expected["type"]
    assert question["data"] == expected["data"]


@asynccontextmanager
async def _client(monkeypatch, *, action=_CLICK, mode="drive", memory=True, live=False, outcome="missing"):
    s, ws = _make_session(monkeypatch, mode=mode)
    s._client_memory_enabled = memory
    adapter = _StubAdapter([action, action, "done 已核对\n"])
    agent = QwenDirectLiveAgent(s, adapter=adapter, db_path=":memory:", idle_disconnect_s=None, heartbeat_s=0.1)
    if live:
        s.live = agent
        await agent.start()
    else:
        s._qwen_text_agent = agent
        s._qwen_text_scope = (agent.spec, s.mode, s.voice_session_id, s.memory_on)
    send = ws.send

    async def receive(raw):
        event = json.loads(raw)
        if event["type"] == "computer.commands" and not _commands(ws) and outcome != "success":
            ws.messages.append(event)
            (item,) = event["data"]["cmds"]
            result = None if outcome == "missing" else {"ok": False, "error": outcome, "observed": {"via": "none"}}
            s.resolve(item["cmd_id"], result)
            return
        await send(raw)

    monkeypatch.setattr(ws, "send", receive)
    try:
        yield agent, adapter, ws
    finally:
        await s.close()


async def _submit(agent, text):
    s = agent.s
    previous = s.job
    await _send(s, "input.text.append", text=text, live_provider=agent.spec)
    if s.job is not previous:
        await s.job
    assert s._qwen_text_agent is agent


@pytest.mark.parametrize("action", [_CLICK, _TYPE])
@pytest.mark.parametrize("memory", [True, False])
@pytest.mark.parametrize("mode", ["drive", "background"])
@pytest.mark.parametrize("platform", ["macos", "windows"])
def test_late_receipt_then_repeated_short_resume_never_reopens_a_text_turn(monkeypatch, action, memory, mode, platform):
    brain_host.as_brain_host(monkeypatch, platform)

    async def run():
        async with _client(monkeypatch, action=action, mode=mode, memory=memory) as (agent, adapter, ws):
            s = agent.s
            s.platform = platform
            await _submit(agent, "请点一下中央的蓝色按钮" if action == _CLICK else "在练习输入框里输入一次苹果")
            (first,) = _commands(ws)
            assert agent.stats["last_error"] == "no_ack" and agent._unconfirmed
            (failure,) = [e["data"] for e in ws.messages if e["type"] == "error"]
            assert failure["code"] == "task" and "未收到客户端执行回执" in failure["message"]
            assert adapter.opens == len(adapter.turn_texts) == 1
            assert not s.pending and not s.acting
            await _send(s, "computer.command.results", results=[{"cmd_id": first["cmd_id"], "ok": True}])
            for seq, text in enumerate(_CASES["resume"], 2):
                s.media(HEADER.pack(1, float(seq), seq) + _jpeg(color=(235, 235, 235) if seq == 2 else (30, 50, 80)))
                before = len(ws.messages)
                await _submit(agent, text)
                assert _commands(ws) == [first]
                assert adapter.opens == len(adapter.turn_texts) == 1
                _assert_question(ws.messages[before:], voice=False)
                assert not s._pending_confirms and not s.pending and not s.acting
                assert not agent._pending_confirm and not agent._pending_ask_options and not agent._busy
            await _submit(agent, "请再点一次蓝色按钮" if action == _CLICK else "再输入一次苹果")
            original, second = _commands(ws)
            assert original["line"] == second["line"] and original["cmd_id"] != second["cmd_id"]

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["drive", "background"])
@pytest.mark.parametrize("action", [_CLICK, _TYPE])
def test_spoken_followup_uses_only_the_local_transcript(monkeypatch, mode, action):
    async def run():
        async with _client(monkeypatch, action=action, mode=mode, live=True) as (agent, adapter, ws):
            goal = "请点一下中央的蓝色按钮" if action == _CLICK else "在练习框里输入苹果"
            await agent._run_utterance(bytes(640), local_transcript=goal)
            (first,) = _commands(ws)
            assert agent.stats["last_error"] == "no_ack"
            for phrase in ("接着做上一项", "继续"):
                start = len(ws.messages)
                await agent._run_utterance(bytes(640), local_transcript=phrase)
                assert _commands(ws) == [first] and len(adapter.turn_texts) == 1
                _assert_question(ws.messages[start:], voice=True)
                assert not agent._busy
            start = len(ws.messages)
            await agent._run_utterance(None, "继续", text_input=True)
            _assert_question(ws.messages[start:], voice=False)
            assert len(adapter.turn_texts) == 1

    asyncio.run(run())


@pytest.mark.parametrize(
    "phrase", ["只核对刚才的结果，不要操作", "继续看第 2 页", "请在框里输入“继续”", "打开新的页面"]
)
def test_specific_request_routes_normally_and_supersedes_the_uncertain_step(monkeypatch, phrase):
    async def run():
        async with _client(monkeypatch) as (agent, adapter, ws):
            await _submit(agent, "请点一下中央的蓝色按钮")
            assert agent.stats["last_error"] == "no_ack"
            adapter._replies = ["done 尚未核实\n", "done 新回复\n"]
            await _submit(agent, phrase)
            await _submit(agent, "继续")
            assert len(adapter.turn_texts) == 3 and len(_commands(ws)) == 1

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["drive", "background"])
def test_native_vad_discards_predicted_repeat_before_execution(monkeypatch, mode):
    from test_qwen_native_vad import VOICE, _native_live, _NativeVadPeer, _RecordingClient, _until

    async def run():
        client = _RecordingClient("missing")
        client.session.owner = True
        client.session.mode = mode
        peer = _NativeVadPeer(
            vad_replies=[
                {"transcript": "在练习框里输入苹果", "reply": _TYPE},
                {"transcript": "接着做上一项", "reply": _TYPE},
            ]
        )
        async with _native_live(monkeypatch, [peer], client=client) as (agent, client, mic, dial):
            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn and agent.turn.done())
            assert client.commands == ['type "苹果"'] and agent.stats["last_error"] == "no_ack"
            previous = agent.turn
            # There is no intervening manual step to reconfigure the fake VAD.
            peer._vad_triggered = False
            peer._buf_bytes = 0
            start = len(client.all_events)
            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn is not previous and agent.turn.done())
            assert client.commands == ['type "苹果"']
            _assert_question(client.all_events[start:], voice=True)
            assert not agent._busy and not agent.worker_failed
            assert not any(e["type"] == "response.create" for e in peer.sent)
            dial.assert_awaited_once()

    asyncio.run(run())


@pytest.mark.parametrize("request_text", ["点一下", "type apple", "right click", "double click", "press tab"])
def test_local_shortcut_tracks_only_plain_click_and_typing(monkeypatch, request_text):
    async def run():
        async with _client(monkeypatch) as (agent, adapter, ws):
            adapter._replies = ["done 正常处理\n"]
            await agent.run_text_once(request_text, pointer=(420, 210))
            assert len(_commands(ws)) == 1 and agent.stats["last_error"] == "no_ack"
            assert not adapter.opens
            start = len(ws.messages)
            await agent.run_text_once("keep going")
            if request_text in ("点一下", "type apple"):
                _assert_question(ws.messages[start:], voice=False)
                assert not adapter.opens and not adapter.turn_texts
            else:
                assert len(adapter.turn_texts) == 1

    asyncio.run(run())


@pytest.mark.parametrize("outcome", ["success", "readonly_mode", "post_permission_denied", "effect_unknown"])
def test_non_missing_receipt_does_not_pause_resume(monkeypatch, outcome):
    async def run():
        async with _client(monkeypatch, outcome=outcome) as (agent, adapter, ws):
            adapter._replies = [_CLICK, "done 已收到\n"]
            await _submit(agent, "请点一下蓝色按钮")
            assert len(_commands(ws)) == 1
            before = len(adapter.turn_texts)
            adapter._replies = ["done 正常处理\n"]
            await _submit(agent, "继续")
            assert len(adapter.turn_texts) == before + 1

    asyncio.run(run())


@pytest.mark.parametrize("change", ["stop", "takeover", "owner", "matter", "permission", "option", "checkpoint"])
def test_superseding_owner_or_pending_dialogue_does_not_inherit_the_guard(monkeypatch, change):
    async def run():
        async with _client(monkeypatch) as (agent, adapter, ws):
            s = agent.s
            await _submit(agent, "请点一下蓝色按钮")
            assert len(_commands(ws)) == 1 and agent.stats["last_error"] == "no_ack"
            if change == "stop":
                await s.stop()
            elif change == "takeover":
                await agent.takeover()
            elif change == "owner":
                s.owner_proof = "new-test-owner"
            elif change == "matter":
                s.coordinator.set_current_matter("different-task")
            elif change == "permission":
                s.note_frames_held("secure")
                s.note_frames_held(None)
            elif change == "option":
                agent._pending_ask_options = ["继续", "结束"]
                agent._awaiting_ask_reply = True
            else:
                agent._checkpoint_paused = True
            s.media(HEADER.pack(1, 2.0, 2) + _jpeg())
            adapter._replies = ["done 新回答\n"]
            await _submit(agent, "继续")
            assert len(adapter.turn_texts) == 2

    asyncio.run(run())


@pytest.mark.parametrize("voice", [False, True])
@pytest.mark.parametrize("action", [_CLICK, _TYPE])
def test_preflight_owns_a_short_reply_even_after_a_missing_receipt(monkeypatch, voice, action):
    from freefall.stardive.engines.native.protocol import PreFlightDecision

    async def run():
        async with _client(monkeypatch, action=action, live=voice) as (agent, adapter, ws):

            async def submit(text):
                if voice:
                    await agent._run_utterance(bytes(640), local_transcript=text)
                else:
                    await _submit(agent, text)

            await submit("请点一下蓝色按钮" if action == _CLICK else "请在练习框里输入苹果")
            (first,) = _commands(ws)
            assert agent.stats["last_error"] == "no_ack"
            decision = PreFlightDecision(action="confirm_scope", question="继续现有任务吗？")
            agent._pending_preflight_decision = decision
            received = []

            async def handle_reply(query, **kwargs):
                received.append((query, agent._pending_preflight_decision))
                return None, "asked"

            monkeypatch.setattr(agent, "_try_codex_slow_brain", handle_reply)
            await submit(_CASES["preflight_reply"])
            assert received == [(_CASES["preflight_reply"], decision)]
            assert _commands(ws) == [first] and len(adapter.turn_texts) == 1
            assert not agent.s.uncertain_input.pending(agent.s)

    asyncio.run(run())


def test_uncertain_input_does_not_cross_sessions(monkeypatch):
    async def run():
        async with _client(monkeypatch) as (old, _, ws), _client(monkeypatch) as (new, adapter, _):
            await _submit(old, "请点一下蓝色按钮")
            assert old.stats["last_error"] == "no_ack"
            adapter._replies = ["done 新回答\n"]
            await _submit(new, "继续")
            assert len(adapter.turn_texts) == 1
            start = len(ws.messages)
            await _submit(old, "继续")
            _assert_question(ws.messages[start:], voice=False)

    asyncio.run(run())


@pytest.mark.parametrize("condition", ["unsent", "zero_delivery", "pre_press", "stale", "non_owner"])
def test_false_or_superseded_no_ack_never_marks_the_successor(monkeypatch, condition):
    async def run():
        async with _client(monkeypatch) as (agent, adapter, ws):
            s = agent.s
            if condition == "non_owner":
                s.owner = False

            async def fake_attempt(lines, *, step):
                step.sent = condition != "unsent"
                step.not_executed = condition == "zero_delivery"
                step.pre_press_veto = condition == "pre_press"
                step.error = "no_ack"
                if condition == "stale":
                    agent.record_takeover("input")
                return []

            monkeypatch.setattr(s, "live_act", fake_attempt)
            await agent.run_text_once("请点一下蓝色按钮")
            assert agent.stats["last_error"] == "no_ack"
            adapter._replies = ["done 新回复\n"]
            await agent.run_text_once("继续")
            assert len(adapter.turn_texts) == 2
            assert not _commands(ws)

    asyncio.run(run())


def test_pending_approval_retains_its_own_token(monkeypatch):
    from freefall.live.qwen_direct import _PendingConfirm
    from freefall.stardive.dsl import ActionCommand

    async def run():
        async with _client(monkeypatch) as (agent, adapter, ws):
            await _submit(agent, "请点一下蓝色按钮")
            assert agent.stats["last_error"] == "no_ack"
            agent._pending_confirm = _PendingConfirm(
                token="example-token",
                summary="点击绿色按钮",
                cmd=ActionCommand("click", {"x": 250, "y": 500}, raw="click 250 500"),
                line="click 320 400",
                mode="drive",
                sensitive_intent=False,
                goal_text="点击绿色按钮",
            )
            adapter._replies = ["done 已核对\n"]
            await _submit(agent, "继续")
            old, approved = _commands(ws)
            assert old["line"] != approved["line"]
            assert approved["confirm_token"] == "example-token"
            assert agent._pending_confirm is None

    asyncio.run(run())


@pytest.mark.parametrize("stop", [False, True])
def test_live_channel_change_preserves_uncertainty_unless_the_user_stopped(monkeypatch, stop):
    async def run():
        async with _client(monkeypatch, live=True) as (agent, _, ws):
            s = agent.s
            await agent._run_utterance(bytes(640), local_transcript="请点一下蓝色按钮")
            assert agent.stats["last_error"] == "no_ack"
            if stop:
                await _send(s, "live.stop")
            else:
                await s.live_stop(notify=False)
            adapter = _StubAdapter(["done 新回答\n"])
            replacement = s._qwen_text_agent = QwenDirectLiveAgent(s, adapter=adapter, db_path=":memory:")
            start = len(ws.messages)
            await replacement.run_text_once("继续")
            if stop:
                assert len(adapter.turn_texts) == 1
            else:
                _assert_question(ws.messages[start:], voice=False)
                assert not adapter.opens
            assert len(_commands(ws)) == 1

    asyncio.run(run())


def test_stop_during_clarification_cannot_publish_a_late_prompt(monkeypatch):
    async def run():
        async with _client(monkeypatch) as (agent, adapter, ws):
            await _submit(agent, "请点一下蓝色按钮")
            assert agent.stats["last_error"] == "no_ack"
            s = agent.s
            entered = asyncio.Event()
            label = s.label

            async def hold_working(value, **kwargs):
                await label(value, **kwargs)
                if value == "Working":
                    entered.set()
                    try:
                        await asyncio.Future()
                    except asyncio.CancelledError:
                        pass

            start = len(ws.messages)
            monkeypatch.setattr(s, "label", hold_working)
            async with asyncio.timeout(2):
                await _send(s, "input.text.append", text="继续", live_provider=agent.spec)
                await entered.wait()
                await s.stop()
            assert not any(e["type"] in ("say", "computer.commands") for e in ws.messages[start:])
            assert len(adapter.turn_texts) == 1
            assert s.status == "Paused" and not agent._busy

    asyncio.run(run())


def test_duplex_local_transcript_does_not_request_a_second_prediction(monkeypatch):
    from test_fastbrain_full_duplex_e2e import SILENCE, _Peer, _Turn, live
    from test_qwen_native_vad import _RecordingClient, _until

    async def run():
        client = _RecordingClient("missing")
        client.session.owner = True
        peer = _Peer([_Turn(_CLICK, "请点蓝色按钮"), _Turn(_CLICK, "继续")])
        async with live(monkeypatch, [peer], client=client) as (agent, client, mic, _):
            await mic.say("请点蓝色按钮")
            await _until(lambda: agent.turn and agent.turn.done())
            assert len(client.commands) == 1 and agent.stats["last_error"] == "no_ack"
            previous = agent.turn
            start = len(client.all_events)
            mic.text = "继续"
            await mic.feed(12)
            await mic.feed(35, SILENCE)
            await _until(lambda: agent.turn is not previous and agent.turn.done())
            _assert_question(client.all_events[start:], voice=True)
            assert len(client.commands) == 1 and not agent._busy
            assert sum(e["type"] == "response.create" for e in peer.sent) == 1

    asyncio.run(run())
