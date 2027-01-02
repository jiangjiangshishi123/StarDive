"""Physical-takeover handoff at the Session and Live boundaries, with synthetic inputs only."""

import asyncio
import json
import sqlite3
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from freefall.stardive.agent_os.takeover_resume import ResumeQuestion
from test_takeover_resume import GOAL, arm, drain, event, frame, nack, session, state


async def _interrupt_text_job(s, resume):
    s.job = asyncio.create_task(asyncio.Event().wait())
    agent = s._qwen_text_agent = SimpleNamespace(
        context=SimpleNamespace(active_primary_goal_text=GOAL),
        _closed=False,
        _active_turn=s.job,
        _pending_confirm=None,
        cancel_tools=lambda: [],
        stop_stream=AsyncMock(),
        run_text_once=resume,
    )
    await nack(s)
    await state(s)
    frame(s, 2)
    assert s._resume_watchdog is not None
    return agent, s._resume_watchdog


@pytest.mark.parametrize("error", [OSError("offline"), sqlite3.OperationalError("database is locked")])
def test_resumed_task_failure_reports_its_cause_once(error):
    async def run():
        async with session() as (s, ws):
            resume = AsyncMock(side_effect=error)
            _, timer = await _interrupt_text_job(s, resume)
            await drain(timer)
            resume.assert_awaited_once_with(GOAL)
            (failure,) = ws.data("error")
            assert failure["terminal"] and failure["code"] == "task"
            assert str(error) in failure["message"]
            assert not ws.data("say") and not ws.data("live.transcript") and not ws.data("computer.commands")
            assert s._pending_resume_question is None and s.takeover_resume.mode == "idle"

    asyncio.run(run())


@pytest.mark.parametrize("interrupt", ["stop", "replacement", "takeover"])
def test_running_recovery_has_no_timer_but_keeps_task_stop_and_readonly_guards(interrupt):
    async def run():
        async with session() as (s, ws):
            entered = asyncio.Event()
            observations = []

            async def resume(goal):
                agent._active_turn = asyncio.current_task()
                observations.append((s._resume_watchdog, s._yielded_resume_ctx, s.job.readonly_resume, goal))
                with pytest.raises(ValueError, match="readonly"):
                    await asyncio.create_task(s.emit("computer.commands", cmds=[{"line": "click 10 10"}]))
                entered.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    # Simulate the old agent's normal turn-entry cleanup arriving late.
                    s.cancel_yield_resume()
                    raise OSError("retired task") from None

            agent, timer = await _interrupt_text_job(s, resume)
            previous = s._yielded_resume_ctx
            await asyncio.wait_for(entered.wait(), 2)
            await state(s, frontmost_bundle="other.viewer")
            if interrupt == "stop":
                await s.stop()
            elif interrupt == "replacement":
                await event(s, "input.text.append", text="检查新页面")
                s.start.assert_awaited_once_with("检查新页面", user=True)
            else:
                await nack(s)
                next_timer = s._resume_watchdog
                assert next_timer is not None and next_timer is not timer
                await s.stop()
                await drain(next_timer)
            await drain(timer)
            assert observations == [(None, None, True, GOAL)]
            assert not previous.conflict_detected
            assert not ws.data("error") and not ws.data("say") and not ws.data("computer.commands")

    asyncio.run(run())


def test_instant_recovery_is_superseded_like_planned_work():
    async def run():
        async with session() as (s, ws):
            entered = asyncio.Event()

            async def run_instant(*args, **kwargs):
                entered.set()
                await asyncio.Future()

            s.run_instant = run_instant
            token = s._readonly_resume.set(1)
            try:
                s.start_instant(GOAL, SimpleNamespace(kind="synthetic"), user=True)
            finally:
                s._readonly_resume.reset(token)
            original = s.job
            await asyncio.wait_for(entered.wait(), 1)
            await event(s, "input.text.append", text="概括新内容")
            assert original.cancelled()
            s.start.assert_awaited_once_with("概括新内容", user=True)
            assert not ws.data("computer.commands")

    asyncio.run(run())


@pytest.mark.parametrize("live", [False, True])
def test_followup_send_failure_stops_without_consuming_the_next_task(live):
    async def run():
        async with session() as (s, ws):
            if live:
                s.live = SimpleNamespace()
            try:
                await drain(arm(s, next_action_is_payment=True))
                assert s._pending_resume_question is not None
                original = ws.send
                ws.send = AsyncMock(side_effect=OSError("offline"))
                await s._handle_resume_reply("继续")
                ws.send = original
                assert s._pending_resume_question is None and s.takeover_resume.mode == "stopped"
            finally:
                s.live = None
            await event(s, "input.text.append", text="概括新页面")
            s.start.assert_awaited_once_with("概括新页面", user=True)

    asyncio.run(run())


def _ask(s):
    s.takeover_resume.ask("needs_instruction")
    question = ResumeQuestion(s.takeover_resume.run_id, None, "needs_instruction", time.monotonic())
    s._pending_resume_question = question
    return question


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("继续", "clarify"),
        ("好", "clarify"),
        ("确认支付", "clarify"),
        ("嗯", "ignore"),
        ("", "ignore"),
        ("取消", "stop"),
        ("停", "stop"),
        ("只读当前页面的标题", "new"),
    ],
)
def test_native_voice_resolves_the_current_question_before_prediction(monkeypatch, text, expected):
    from test_qwen_native_vad import VOICE, _native_live, _NativeVadPeer, _RecordingClient, _until

    class _LateTranscriptPeer(_NativeVadPeer):
        def _emit_vad_completion(self, spec):
            super()._emit_vad_completion({**spec, "transcript": ""})
            self.inbox.put_nowait(
                json.dumps(
                    {
                        "type": "conversation.item.input_audio_transcription.completed",
                        "item_id": "vad_audio_1",
                        "transcript": spec["transcript"],
                    }
                )
            )

    async def run():
        reply = "done 新回答\n" if expected == "new" else "click 10 10\ndone 旧回答\n"
        peer_class = _LateTranscriptPeer if text == "好" else _NativeVadPeer
        peer = peer_class(vad_replies=[{"transcript": text, "reply": reply}])
        async with _native_live(monkeypatch, [peer], client=_RecordingClient()) as (agent, client, mic, dial):
            s = client.session
            question = _ask(s)
            await mic.feed(12, VOICE)
            await _until(lambda: agent.turn and agent.turn.done())
            assert not client.commands and not agent._busy and not agent.worker_failed
            assert not any(e["type"] in ("say", "confirm.request", "app.quit") for e in client.all_events)
            replies = [
                e["data"] for e in client.all_events if e["type"] == "live.transcript" and e["data"]["role"] == "agent"
            ]
            if expected == "new":
                assert s._pending_resume_question is None and s.takeover_resume.mode == "idle"
                assert [r["text"] for r in replies] == ["新回答"]
            elif expected == "stop":
                assert s._pending_resume_question is None and s.takeover_resume.mode == "stopped"
                assert not any("旧回答" in r["text"] for r in replies)
            else:
                assert s._pending_resume_question is question
                assert agent._last_ingested_agent_os_turn is None
                assert not agent.context.active_primary_goal_text
                if expected == "clarify":
                    (response,) = replies
                    assert response == {
                        "kind": "question",
                        "role": "agent",
                        "final": True,
                        "text": "操作仍已暂停。请说明目标和具体操作。",
                    }
                else:
                    assert not replies
            dial.assert_awaited_once()

    asyncio.run(run())


@pytest.mark.parametrize("text", ["继续", "查看新页面", "嗯"])
def test_an_utterance_older_than_the_question_cannot_consume_it(monkeypatch, text):
    from test_qwen_native_vad import VOICE, _native_live, _NativeVadPeer

    async def run():
        async with _native_live(monkeypatch, [_NativeVadPeer()]) as (agent, client, mic, dial):
            s = client.session
            question = _ask(s)
            await agent._run_utterance(VOICE, local_transcript=text, utterance_started_at=question.asked_at - 0.1)
            assert s._pending_resume_question is question and not client.answers and not client.commands
            assert not agent._busy and agent._last_ingested_agent_os_turn is None
            dial.assert_not_awaited()

    asyncio.run(run())


def test_failing_old_question_cannot_cancel_its_successor():
    async def run():
        async with session() as (s, ws):
            entered, release = asyncio.Event(), asyncio.Event()

            async def fail_late(raw):
                entered.set()
                await release.wait()
                raise OSError("offline")

            _ask(s)
            ws.send = fail_late
            reply = asyncio.create_task(s._handle_resume_reply("好"))
            await asyncio.wait_for(entered.wait(), 1)
            s.cancel_yield_resume()
            current = _ask(s)
            release.set()
            assert await reply
            assert s._pending_resume_question is current and s.takeover_resume.mode == "asking"

    asyncio.run(run())


def test_a_terminal_task_error_is_not_replaced_by_a_cleanup_error():
    async def run():
        async with session() as (s, ws):

            async def resume(goal):
                await s.emit("error", code="task", message="offline")
                raise OSError("late cleanup")

            _, timer = await _interrupt_text_job(s, resume)
            await drain(timer)
            assert [e["message"] for e in ws.data("error")] == ["offline"]
            assert not ws.data("say") and not s._pending_resume_question

    asyncio.run(run())


@pytest.mark.parametrize("text", ["继续", "好", "停"])
def test_duplex_reply_cannot_rebind_queued_speech_after_takeover(monkeypatch, text):
    from unittest.mock import Mock

    from test_fastbrain_full_duplex_e2e import _Peer, _Turn, live
    from test_qwen_native_vad import _RecordingClient, _until

    async def run():
        peer = _Peer([_Turn("click 500 500", text), _Turn("done 旧回答")])
        async with live(monkeypatch, [peer], client=_RecordingClient()) as (agent, client, mic, dial):
            question = _ask(client.session)
            agent.duplex.rebind = True
            rebind = Mock(wraps=agent.duplex.mailbox.rebind_after_nack)
            monkeypatch.setattr(agent.duplex.mailbox, "rebind_after_nack", rebind)
            await mic.say(text)
            await _until(lambda: agent._last_barge_was_stop or (agent.turn and agent.turn.done()))
            rebind.assert_not_called()
            assert not client.commands and not agent.worker_failed
            if text == "停":
                assert client.session._pending_resume_question is None
                assert client.session.takeover_resume.mode == "stopped"
            else:
                assert client.session._pending_resume_question is question
                assert client.answers == ["操作仍已暂停。请说明目标和具体操作。"]
                assert not agent.context.active_primary_goal_text

    asyncio.run(run())


def test_cancelled_delivery_retires_the_unseen_question():
    async def run():
        async with session() as (s, ws):
            ws.send = AsyncMock(side_effect=asyncio.CancelledError)
            await drain(arm(s, next_action_is_payment=True))
            assert s._pending_resume_question is None and s.takeover_resume.mode == "stopped"

    asyncio.run(run())


@pytest.mark.parametrize("response", ["继续", "好", "嗯"])
def test_reply_before_the_question_never_starts_a_new_task(response):
    async def run():
        async with session() as (s, ws):
            timer = arm(s, next_action_is_payment=True)
            await event(s, "input.text.append", text=response)
            s.start.assert_not_awaited()
            await drain(timer)
            (question,) = ws.data("say")
            assert "支付" in question["text"] and question["kind"] == "question"

    asyncio.run(run())


def test_changed_target_during_reobservation_still_requires_a_new_instruction():
    async def run():
        async with session() as (s, ws):

            async def change_target():
                await state(s, frontmost_bundle="other.viewer")

            s.fresh = change_target
            resume = AsyncMock()
            _, timer = await _interrupt_text_job(s, resume)
            await drain(timer)
            resume.assert_not_awaited()
            assert ws.data("say")[0]["kind"] == "question"
            assert not ws.data("error") and not ws.data("computer.commands")

    asyncio.run(run())


def test_delayed_local_barge_in_keeps_the_original_speech_time(monkeypatch):
    from freefall.audio import local_speech
    from freefall.live.qwen_direct import QwenDirectLiveAgent
    from test_qwen_direct_session import _pcm24k_tone, _StubAdapter
    from test_qwen_live_control import Client

    async def run():
        checking, release = asyncio.Event(), asyncio.Event()

        async def transcribe(self, pcm, rate):
            checking.set()
            await release.wait()
            return "查看新页面"

        monkeypatch.setattr(local_speech, "is_bundled", lambda _: True)
        monkeypatch.setattr(local_speech.LocalTranscription, "transcribe", transcribe)
        client = Client("success")
        s = client.session
        adapter = _StubAdapter(["done 旧回答\n"])
        agent = s.live = QwenDirectLiveAgent(s, adapter=adapter, db_path=":memory:")
        await agent.start()
        try:
            async with asyncio.timeout(3):
                client.frame(1)
                agent._busy = True
                agent.feed_audio(_pcm24k_tone(160))
                agent.flush_audio()
                await checking.wait()
                question = _ask(s)
                agent._busy = False
                release.set()
                while agent.turn is None:
                    await asyncio.sleep(0)
                await agent.turn
                assert s._pending_resume_question is question
                assert not client.answers and not client.commands and not adapter.turn_texts
        finally:
            await agent.close()

    asyncio.run(run())
