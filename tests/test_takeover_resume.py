"""Real Session/JSON boundary, synthetic screen and transport only."""

import asyncio
import json
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, call

import pytest
from jsonschema import Draft202012Validator

from freefall.config import Config
from freefall.server.session import Session
from freefall.stardive.agent_os.takeover_resume import NackReason, TakeoverResumeController, parse_nack_reason
from freefall.types import Frame

GOAL = "只读，概括当前屏幕"


class Socket:
    def __init__(self):
        self.events = []
        self.fail = False

    async def send(self, raw):
        event = json.loads(raw)
        if self.fail and event["type"] == "say":
            raise OSError("offline transport closed")
        self.events.append(event)

    def data(self, kind):
        return [e["data"] for e in self.events if e["type"] == kind]


async def event(s, kind, **data):
    await s.receive(json.dumps({"type": kind, "ts": 1.5, "data": data}))


async def state(s, **fields):
    data = {
        "held": [],
        "frontmost_app": "Viewer",
        "frontmost_bundle": "example.viewer",
        "ax_focus": {"role": "AXButton", "title": "Overview"},
    }
    data.update(fields)
    await event(s, "client.state", **data)


def frame(s, captured, pixels=b"synthetic", **fields):
    meta = dict(display=1, scale=1, region=[0, 0, 80, 60], captured=captured, client_ts=captured, meta_received=True)
    meta.update(fields)
    return s.ring.push(Frame(pixels, 80, 60, s.clock.now(), meta=meta))


@asynccontextmanager
async def session():
    ws = Socket()
    s = Session(Config(provider="fake", decider="fake", stt="off", live_provider=""), ws)
    s.takeover_resume = TakeoverResumeController(resume_idle_s=0.1)
    s.owner = True
    s.displays = {1: {"id": 1, "width_pt": 80, "height_pt": 60, "origin": [0, 0]}}
    s.display = 1
    s.start = AsyncMock()
    await state(s)
    frame(s, 1)
    try:
        yield s, ws
    finally:
        await s.close()


def arm(s, goal=GOAL, **kwargs):
    s.takeover_resume.on_interrupt(NackReason.USER_TAKEOVER)
    task = s.arm_yield_resume(goal=goal, window_identity="Viewer", poll_interval_s=0.05, **kwargs)
    assert task is not None
    return task


async def drain(task):
    with suppress(asyncio.CancelledError):
        await asyncio.wait_for(task, 2)


def current_task(s, goal=GOAL, user=True):
    task = s.tasks.add(goal, activate=True)
    if user:
        s.mark_user_task(task)
    s.current = task.id
    return task.id


async def nack(s, **fields):
    data = {"scope": "user-input", "reason": "user_takeover", "cmd_ids": [], "released": []}
    data.update(fields)
    await event(s, "computer.input.nack", **data)


@pytest.mark.parametrize(
    "stop", ["direct", "controller", "legacy", "explicit_stop", "escape", "permission", "sleep", "unknown"]
)
def test_stop_retires_the_watchdog_before_any_await(stop):
    async def run():
        async with session() as (s, ws):
            task = arm(s)
            await state(s)
            frame(s, 2)
            if stop == "direct":
                await s.stop()
            elif stop == "controller":
                s.takeover_resume.on_interrupt(NackReason.EXPLICIT_STOP)
                s.cancel_yield_resume()
            elif stop in ("escape", "permission"):
                await nack(s, scope=stop)  # contradictory user_takeover reason must not win
            elif stop == "legacy":
                await event(s, "computer.input.nack", scope="user-input")
            else:
                await nack(s, reason=stop)
            await drain(task)
            s.start.assert_not_awaited()
            assert s.takeover_resume.mode == "stopped" and not ws.data("say")

    asyncio.run(run())


@pytest.mark.parametrize("scope", ["escape", "permission", None, "other"])
def test_physical_reason_alone_cannot_override_hard_scope(scope):
    assert parse_nack_reason(scope, "user_takeover") != NackReason.USER_TAKEOVER


@pytest.mark.parametrize(
    "change",
    [
        "app",
        "bundle",
        "focus",
        "edit",
        "hold",
        "away_back",
        "display",
        "changed",
        "stale",
        "no_frame",
        "no_state",
        "write",
    ],
)
def test_missing_or_conflicting_target_asks_once_without_approval(change):
    async def run():
        async with session() as (s, ws):
            task = arm(s, "发送报告" if change == "write" else GOAL)
            if change == "away_back":
                await state(s, frontmost_app="Other")
            if change == "hold":
                await state(s, frames_held="secure")
            if change != "no_state":
                await state(
                    s,
                    **{
                        "app": {"frontmost_app": "Other"},
                        "bundle": {"frontmost_bundle": "example.other"},
                        "focus": {"ax_focus": {"role": "AXButton", "title": "Different"}},
                        "edit": {"ax_focus": {"role": "AXTextArea", "title": "Overview"}},
                    }.get(change, {}),
                )
            if change != "no_frame":
                frame(
                    s,
                    1 if change == "stale" else 2,
                    b"edited" if change == "changed" else b"synthetic",
                    display=9 if change == "display" else 1,
                )
            await drain(task)
            s.start.assert_not_awaited()
            (question,) = ws.data("say")
            assert question["kind"] == "question" and "options" not in question
            assert s.takeover_resume.mode == "asking"
            assert not ws.data("computer.commands") and not ws.data("confirm.request") and not s.pending

    asyncio.run(run())


@pytest.mark.parametrize("windows", [False, True])
def test_validated_readonly_goal_resumes_original_user_task_once(windows):
    async def run():
        async with session() as (s, ws):
            shape = (
                {
                    "frontmost_app": None,
                    "frontmost_bundle": "viewer.exe",
                    "ax_focus": {"role": "button", "title": "Overview"},
                }
                if windows
                else {}
            )
            await state(s, **shape)
            key = current_task(s)
            await nack(s)
            task = s._resume_watchdog
            assert task is not None
            await state(s, **shape)
            frame(s, 2)
            await drain(task)
            s.start.assert_awaited_once_with(GOAL, user=True, key=key)
            assert not ws.data("say") and not ws.data("computer.commands")

    asyncio.run(run())


def test_stop_during_takeover_cleanup_cannot_rearm_original_goal():
    async def run():
        async with session() as (s, ws):
            entered, release = asyncio.Event(), asyncio.Event()
            original = s.publish_tasks

            async def blocked_publish(*args, **kwargs):
                entered.set()
                await release.wait()
                await original(*args, **kwargs)

            s.publish_tasks = blocked_publish
            current_task(s)
            older = asyncio.create_task(nack(s))
            await asyncio.wait_for(entered.wait(), 1)
            stopping = asyncio.create_task(s.stop())
            await asyncio.sleep(0)  # let the explicit stop queue behind the lock
            assert not stopping.done()
            release.set()
            await asyncio.gather(older, stopping)
            assert s._resume_watchdog is None and s.takeover_resume.mode == "stopped"
            assert not ws.data("say")
            s.start.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize("spoken", [False, True])
def test_question_neither_approves_nor_eats_the_next_instruction(spoken):
    async def run():
        async with session() as (s, ws):
            await drain(arm(s, next_action_is_payment=True))
            assert s.takeover_resume.mode == "asking"
            await event(s, "input.text.append", text="同意", spoken=spoken)
            s.start.assert_not_awaited()
            assert not s._pending_confirms and not ws.data("confirm.request")
            await event(s, "input.text.append", text="概括新的画面", spoken=spoken)
            s.start.assert_awaited_once_with("概括新的画面", user=True)
            assert s.takeover_resume.mode != "asking"
            assert not ws.data("computer.commands")

    asyncio.run(run())


def test_failed_question_send_stays_stopped_without_a_phantom_pending_reply():
    async def run():
        async with session() as (s, ws):
            ws.fail = True
            await drain(arm(s, next_action_is_payment=True))
            assert s.takeover_resume.mode == "stopped"
            assert not ws.data("say") and not s.pending
            s.start.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize("physical", [True, False])
def test_only_readonly_physical_takeover_preserves_the_stream(physical):
    async def run():
        async with session() as (s, ws):
            cancellations = []
            agent = SimpleNamespace(
                _in_readonly_slow_brain=True,
                _interrupt_seq=4,
                _slow_brain_saw_input_takeover=False,
                cancel_tools=lambda: cancellations.append(True) or [],
            )
            s._qwen_text_agent = agent
            try:
                await nack(s, reason="user_takeover" if physical else "explicit_stop")
                assert bool(cancellations) is not physical
                assert agent._slow_brain_saw_input_takeover is physical
                assert s._resume_watchdog is None
            finally:
                s._qwen_text_agent = None

    asyncio.run(run())


@pytest.mark.parametrize("interrupt", ["stop", "target", "new_request"])
def test_no_reactivation_when_startup_returns_late(interrupt):
    async def run():
        async with session() as (s, ws):
            entered, release = asyncio.Event(), asyncio.Event()

            async def slow_wait():
                entered.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    # Simulate cleanup consuming cancellation. The generation must still block the old run.
                    await release.wait()

            del s.start
            s.wait_finishing_job = slow_wait
            s._require_key_async = AsyncMock()
            s.brain = lambda *_a, **_kw: SimpleNamespace()
            s.plan = AsyncMock()
            key = current_task(s)
            await nack(s)
            task = s._resume_watchdog
            await state(s)
            frame(s, 2)
            await asyncio.wait_for(entered.wait(), 1)
            if interrupt == "stop":
                await s.stop()
            elif interrupt == "target":
                await state(s, frontmost_bundle="example.other")
            else:
                s.start = AsyncMock()
                await event(s, "input.text.append", text="看看新的画面")
                s.start.assert_awaited_once_with("看看新的画面", user=True)
            release.set()
            await drain(task)
            assert s.current is None and s.describe(s.tasks.get(key))["state"] == "stopped"
            assert len(s.tasks.list()) == 1
            s.plan.assert_not_called()
            assert not ws.data("computer.commands")

    asyncio.run(run())


def test_automatic_readonly_turn_cannot_post_input_even_from_a_child_task():
    async def run():
        async with session() as (s, ws):
            del s.start
            s._require_key_async = AsyncMock()
            s.brain = lambda *_a, **_kw: SimpleNamespace()
            entered = asyncio.Event()

            async def plan(_brain, task, _routine):
                assert task.id == key
                entered.set()
                for kind in ("computer.commands", "confirm.request", "app.quit"):
                    with pytest.raises(ValueError, match="readonly"):
                        await asyncio.create_task(s.emit(kind, cmds=[{"line": "click 10 10"}]))

            s.plan = plan
            key = current_task(s)
            await nack(s)
            task = s._resume_watchdog
            await state(s)
            frame(s, 2)
            await drain(task)
            assert s.job is not None
            await s.job
            assert entered.is_set()
            assert not ws.data("computer.commands") and not ws.data("confirm.request") and not ws.data("app.quit")
            # The guard is local to the automatic run. New explicit commands still use the normal wire.
            await s.emit("computer.commands", cmds=[{"line": "wait 1"}])
            assert len(ws.data("computer.commands")) == 1

    asyncio.run(run())


def test_shared_ask_envelopes_match_both_client_decoders():
    root = Path(__file__).resolve().parents[1] / "protocol"
    fixtures = json.loads((root / "client-contract/takeover_resume_cases.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(json.loads((root / "freefall-protocol.v1.json").read_text(encoding="utf-8")))

    async def run():
        for example, followup in zip(fixtures["questions"], fixtures["followups"], strict=True):
            validator.validate(example)
            validator.validate(followup)
            async with session() as (s, ws):
                live = example["type"] == "live.transcript"
                try:
                    if live:
                        s.live = SimpleNamespace()
                    await drain(arm(s, next_action_is_payment=not live))
                    (question,) = ws.events
                    validator.validate(question)
                    assert question["type"] == example["type"]
                    assert question["data"] == example["data"]
                    await event(s, "input.text.append", text="好")
                    _, reply = ws.events
                    validator.validate(reply)
                    assert reply["type"] == followup["type"] == example["type"]
                    assert reply["data"] == followup["data"]
                    assert not s._pending_confirms and not s.pending
                finally:
                    s.live = None

    asyncio.run(run())


def test_an_idle_agents_old_goal_is_not_the_interrupted_task():
    async def run():
        async with session() as (s, ws):
            idle = SimpleNamespace(
                context=SimpleNamespace(active_primary_goal_text=GOAL),
                _closed=False,
                _active_turn=None,
                _pending_confirm=None,
                cancel_tools=lambda: [],
                run_text_once=AsyncMock(),
            )
            s._qwen_text_agent = idle
            try:
                # Unrelated work, such as inserting a previous answer, has no agent goal.
                s.job = asyncio.create_task(asyncio.Event().wait())
                await nack(s)
                assert s._resume_watchdog is None
                assert not ws.data("say")
                idle.run_text_once.assert_not_called()
            finally:
                s._qwen_text_agent = None

    asyncio.run(run())


def test_takeover_while_awaiting_a_payment_never_converts_a_reply_to_approval():
    async def run():
        async with session() as (s, ws):
            pending = SimpleNamespace(summary="请确认支付", goal_text="支付")
            agent = SimpleNamespace(
                context=SimpleNamespace(active_primary_goal_text="支付"),
                _closed=False,
                _active_turn=None,
                _pending_confirm=pending,
                cancel_tools=lambda: [],
                run_text_once=AsyncMock(),
            )
            s._qwen_text_agent = agent
            try:
                await nack(s)
                assert agent._pending_confirm is None
                await drain(s._resume_watchdog)
                (question,) = ws.data("say")
                assert question["kind"] == "question" and "支付" in question["text"]
                await event(s, "input.text.append", text="确认支付")
                assert not ws.data("computer.commands") and not ws.data("confirm.request")
                s.start.assert_not_awaited()
                agent.run_text_once.assert_not_awaited()
                await s.stop()
                assert s._pending_resume_question is None
            finally:
                s._qwen_text_agent = None

    asyncio.run(run())


def test_stop_during_reobservation_discards_even_a_late_success():
    async def run():
        async with session() as (s, ws):
            entered = asyncio.Event()

            async def fresh():
                entered.set()
                with suppress(asyncio.CancelledError):
                    await asyncio.Future()

            s.fresh = fresh
            current_task(s)
            await nack(s)
            task = s._resume_watchdog
            await state(s)
            frame(s, 2)
            observed = asyncio.create_task(entered.wait())
            await asyncio.wait({observed, task}, timeout=1, return_when=asyncio.FIRST_COMPLETED)
            assert entered.is_set() and not task.done()
            await s.stop()
            await drain(task)
            assert s._pending_resume_question is None
            s.start.assert_not_awaited()
            assert not ws.data("say")

    asyncio.run(run())


@pytest.mark.parametrize("action", ["task.dismiss", "task.finish", "task.activate", "cancel", "memory"])
def test_stopped_questions_are_bound_to_one_user_run(action):
    async def run():
        async with session() as (s, ws):
            key = current_task(s, "发送消息")
            await nack(s)
            await drain(s._resume_watchdog)
            (question,) = ws.data("say")
            assert question["kind"] == "question" and not ws.data("confirm.request")
            original = s._pending_resume_question
            assert original.task_id == key
            if action == "memory":
                s.set_memory("", enabled=False)
            elif action == "cancel":
                await event(s, "input.text.append", text="取消")
            else:
                await event(s, action, task_id=key)
            assert not s._pending_resume_question
            assert s.takeover_resume.run_id != original.run_id
            if action == "task.activate":
                s.start.assert_awaited_once_with("发送消息", user=True, key=key)
            else:
                s.start.assert_not_awaited()
            assert not ws.data("computer.commands") and not s._pending_confirms

    asyncio.run(run())


@pytest.mark.parametrize(
    "command",
    ["click 500 500", "hold_key right 600", "combo\nhold_key shift\nclick 500 500\nrelease_key shift\nend"],
    ids=["click", "timed_keys", "combo"],
)
def test_qwen_typed_readonly_recovery_reuses_the_original_goal_and_never_types(monkeypatch, command):
    from freefall.live.qwen_direct import QwenDirectLiveAgent
    from test_qwen_direct_session import _StubAdapter, _jpeg

    monkeypatch.setenv("STARDIVE_SLOW_BRAIN", "off")

    async def run():
        entered = asyncio.Event()

        class Adapter(_StubAdapter):
            async def stream_turn(self, **kwargs):
                if not entered.is_set():
                    entered.set()
                    await asyncio.Future()
                async for token in super().stream_turn(**kwargs):
                    yield token

        async with session() as (s, ws):
            s.capabilities.add("input.timed_keys.v1")
            adapter = Adapter([f"{command}\ndone 意外操作\n", "done 只读观察\n"])
            agent = s._qwen_text_agent = QwenDirectLiveAgent(s, adapter=adapter, db_path=":memory:", max_steps=2)
            agent.run_text_once = AsyncMock(wraps=agent.run_text_once)
            pixels = _jpeg(80, 60)
            frame(s, 1.25, pixels)
            s.job = asyncio.create_task(agent.run_text_once(GOAL))
            await asyncio.wait_for(entered.wait(), 2)
            assert agent.context.active_primary_goal_text == GOAL
            await nack(s)
            task = s._resume_watchdog
            assert task is not None
            await state(s)
            frame(s, 2, pixels)
            await drain(task)
            assert agent.run_text_once.await_args_list == [call(GOAL), call(GOAL)]
            assert agent.stats["turns"] == 2
            assert agent.stats["readonly_blocks"] == 1
            assert not agent._held_keys
            assert not ws.data("computer.commands") and not ws.data("confirm.request")
            assert not s._pending_resume_question
            s.start.assert_not_awaited()

    asyncio.run(run())


def test_a_new_user_task_supersedes_an_already_started_readonly_recovery():
    async def run():
        async with session() as (s, ws):
            began = asyncio.Event()

            async def plan(_brain, task, _routine):
                if not began.is_set():
                    began.set()
                    await asyncio.Future()

            del s.start
            s._require_key_async = AsyncMock()
            s.brain = lambda *_a, **_kw: SimpleNamespace()
            s.plan = plan
            key = current_task(s)
            await nack(s)
            await state(s)
            frame(s, 2)
            await asyncio.wait_for(began.wait(), 1)
            original = s.job
            await event(s, "input.text.append", text="概括新内容")
            assert original.done()
            assert s.current is not None and s.current != key
            assert s.tasks.get(s.current).title == "概括新内容"
            assert s.describe(s.tasks.get(key))["state"] == "stopped"
            assert not ws.data("computer.commands")
            await s.job

    asyncio.run(run())


def test_cleanup_send_failure_cannot_leave_a_rearmable_goal():
    async def run():
        async with session() as (s, ws):
            current_task(s)
            s.publish_tasks = AsyncMock(side_effect=OSError("transport closed"))
            with pytest.raises(OSError):
                await nack(s)
            assert not s.takeover_resume.auto_resume_allowed
            assert s._yielded_resume_ctx is None
            assert s._resume_watchdog is None
            assert not s._pending_resume_question
            assert not ws.data("say")

    asyncio.run(run())


@pytest.mark.parametrize("arrives_after_motion", [True, False])
def test_a_frame_from_before_the_last_pointer_motion_is_not_a_new_observation(arrives_after_motion):
    async def run():
        async with session() as (s, ws):
            await state(s, pointer={"x": 5, "y": 5})
            key = current_task(s)
            await nack(s)
            task = s._resume_watchdog
            frame(s, 2)
            await state(s, pointer={"x": 55, "y": 30})
            if arrives_after_motion:
                frame(s, 3)
            await drain(task)
            if arrives_after_motion:
                s.start.assert_awaited_once_with(GOAL, user=True, key=key)
            else:
                s.start.assert_not_awaited()
                assert ws.data("say")[0]["kind"] == "question"

    asyncio.run(run())


@pytest.mark.parametrize(
    ("fields", "held"),
    [
        ({"released": ["shift"], "cmd_ids": []}, False),
        ({"cmd_ids": ["c_1"], "released": []}, False),
        ({}, False),
        ({"cmd_ids": [], "released": []}, True),
    ],
    ids=["released", "in_flight", "missing", "held"],
)
def test_unsettled_or_incomplete_input_nack_never_resumes_even_a_readonly_goal(fields, held):
    async def run():
        async with session() as (s, ws):
            current_task(s)
            if held:
                s.held.add("shift")
            await event(s, "computer.input.nack", scope="user-input", reason="user_takeover", **fields)
            task = s._resume_watchdog
            assert not s.held and s.status == "Paused"
            await state(s)
            frame(s, 2)
            await drain(task)
            s.start.assert_not_awaited()
            assert ws.data("say")[0]["kind"] == "question"
            assert not ws.data("computer.commands")

    asyncio.run(run())
