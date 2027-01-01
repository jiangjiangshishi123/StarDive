"""Synthetic single-display turns through Session, QwenDuplex, LazyTransport and the real adapter."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from PIL import Image

from freefall.config import Config
from freefall.live.qwen_direct import QwenDirectLiveAgent
from freefall.server.session import HEADER, Session
from freefall.stardive.adapters.qwen_realtime import QwenRealtimeAdapter
from test_qwen_live_text_input import _FakeWS, _jpeg

QUESTION = "请只读出屏幕里的项目编号，不要操作。"
ANSWER = "合成样例甲"
IMAGE = "input_image_buffer.append"
TEXT = "conversation.item.create"
GENERATE = "response.create"
FIRST = _jpeg(color=(178, 32, 39))
SECOND = _jpeg(color=(31, 59, 179))


def test_readonly_view_imports_before_realtime_adapter(tmp_path):
    # The session imports above would otherwise hide a circular import on first use.
    src = Path(__file__).resolve().parents[1] / "src"
    code = (
        "import sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from freefall.live.qwen_readonly import ReadonlyView, ViewUnavailable\n"
        "from freefall.stardive.adapters.qwen_realtime import QwenRealtimeAdapter\n"
    )
    env = {"HOME": str(tmp_path), "USERPROFILE": str(tmp_path)}
    if "SYSTEMROOT" in os.environ:
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    subprocess.run([sys.executable, "-I", "-B", "-c", code, str(src)], cwd=tmp_path, env=env, check=True, timeout=20)


def _patch(box):
    with Image.open(io.BytesIO(FIRST)) as im:
        im.paste((255, 255, 255), box)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=80)
        return buf.getvalue()


class _Peer:
    def __init__(self):
        self.sent = []
        self.pending = asyncio.Queue()
        self.pending.put_nowait({"type": "session.created"})
        self.change = lambda event: None
        self.reply = f"done {ANSWER}\n"
        self.closed = False

    async def recv(self):
        event = await self.pending.get()
        self.change(event["type"])
        return json.dumps(event)

    async def send(self, raw):
        event = json.loads(raw)
        self.sent.append(event)
        self.change(event["type"])
        if event["type"] == "session.update":
            self.pending.put_nowait({"type": "session.updated", "session": event["session"]})
        elif event["type"] == GENERATE:
            self.pending.put_nowait({"type": "response.text.delta", "delta": self.reply})
            self.pending.put_nowait({"type": "response.done", "response": {"status": "completed"}})

    async def close(self):
        self.closed = True

    def events(self, kind):
        return [event for event in self.sent if event["type"] == kind]

    def assert_image(self, expected):
        [event] = self.events(IMAGE)
        with Image.open(io.BytesIO(base64.b64decode(event["image"]))) as im:
            r, _, b = im.getpixel((im.width // 2, im.height // 2))
        assert (r > b) == (expected == FIRST)


class _Turn:
    def __init__(self, platform):
        self.client = _FakeWS([None])
        s = self.session = Session(Config(provider="fake", decider="local", stt="none"), self.client)
        s.owner = True
        s.platform = platform
        s.mode = "drive"
        s.modes.update({"drive", "background"})
        s.display = 1
        s.displays[1] = {"origin": [0.0, 0.0], "width_pt": 1280, "height_pt": 800}
        fixture = Path(__file__).resolve().parents[1] / "protocol/client-contract/client_state_cases.json"
        states = json.loads(fixture.read_text(encoding="utf-8"))["cases"]
        s.state = next(
            c["client_state"] for c in states if c["platform"] == platform and not c["expect_terminal_context"]
        )
        self.show(FIRST)
        self.peer = _Peer()
        self.opens = 0
        adapter = QwenRealtimeAdapter("offline", max_hot_ws_turns=4)

        async def dial():
            self.opens += 1
            self.peer.change("dial")
            return self.peer

        adapter._dial = dial
        self.agent = s._qwen_text_agent = QwenDirectLiveAgent(
            s, adapter=adapter, db_path=":memory:", speak=False, stream_audio_live=False
        )
        assert self.agent.duplex.native_stream

    def show(self, data):
        seq = self.session.ring.seq + 1
        self.session.media(HEADER.pack(1, float(seq), seq) + data)
        frame = self.session.ring.newest()
        meta = dict(seq=seq, display=1, scale=1.0, region=[0, 0, 1280, 800], captured=float(seq))
        self.session._apply_fullscreen_meta_fields(frame, meta)
        self.session._finish_fullscreen_meta(frame, meta)

    def change_at(self, stage, change):
        self.peer.change = lambda event: change() if event == stage else None

    async def run(self, question=QUESTION):
        await asyncio.wait_for(self.agent.run_text_once(question), 5)
        assert self.opens == 1 and self.peer.closed
        assert not any(m["type"] == "computer.commands" for m in self.client.messages)

    def says(self):
        return [m["data"]["text"] for m in self.client.messages if m["type"] in ("say", "live.transcript")]

    def assert_paused(self):
        assert not any(ANSWER in text for text in self.says())
        messages = self.says() + [m["data"]["message"] for m in self.client.messages if m["type"] == "error"]
        assert any("暂停" in text or "无法核实" in text or "已变化" in text for text in messages)
        assert not self.agent.context.dialogue_history
        assert not self.agent.context.history_frame_steps()
        assert not self.agent.context._window_turns
        assert not self.agent._last_reported_goal


@asynccontextmanager
async def _turn(platform="macos"):
    turn = _Turn(platform)
    try:
        yield turn
    finally:
        await turn.session.close()


@pytest.mark.parametrize(
    "stage", ["unchanged", "heartbeat", "clock", "dial", "session.updated", "input_audio_buffer.append"]
)
def test_readonly_wire_uses_one_current_view(stage):
    async def run():
        async with _turn() as t:
            if stage == "heartbeat":
                t.change_at(GENERATE, lambda: t.show(FIRST))
            elif stage == "clock":
                t.change_at(GENERATE, lambda: t.show(_patch((1230, 0, 1280, 24))))
            else:
                t.change_at(stage, lambda: t.show(SECOND))
            await t.run()
            changed = stage not in ("unchanged", "heartbeat", "clock")
            t.peer.assert_image(SECOND if changed else FIRST)
            assert len(t.peer.events(GENERATE)) == len(t.peer.events(TEXT)) == 1
            assert t.says() == [ANSWER]
            assert len(t.agent.context.dialogue_history) == 1
            [record] = t.agent.context._window_turns
            assert record.frame.seq == (2 if changed else 1)
            assert record.ts == record.frame.frame_ts
            if changed:
                assert record.ts == t.session.ring.newest().t
                header = f"seq={record.frame.seq} t={record.ts:.3f}s"
                assert header in record.user_text
                assert header in str(t.peer.events(TEXT))
                assert t.agent._uploaded_ws_frames[-1][1].seq == 2

    asyncio.run(run())


@pytest.mark.parametrize("stage", [IMAGE, TEXT, "input_audio_buffer.commit", GENERATE, "response.done"])
def test_readonly_change_after_first_content_stops_without_resending(stage):
    async def run():
        async with _turn() as t:
            t.change_at(stage, lambda: t.show(SECOND))
            await t.run()
            t.peer.assert_image(FIRST)
            assert len(t.peer.events(TEXT)) == int(stage != IMAGE)
            assert len(t.peer.events(GENERATE)) == int(stage in (GENERATE, "response.done"))
            t.assert_paused()

    asyncio.run(run())


@pytest.mark.parametrize("platform", ["macos", "windows"])
@pytest.mark.parametrize("change", ["focus", "bundle", "display", "owner", "hold", "takeover", "discard"])
def test_readonly_target_or_authority_change_before_content(platform, change):
    async def run():
        async with _turn(platform) as t:
            s = t.session

            def mutate():
                if change == "focus":
                    s.state["ax_focus"]["context"] = "Other page"
                elif change == "bundle":
                    s.state["frontmost_bundle"] = "other.app"
                elif change == "display":
                    s.display = 2
                elif change == "owner":
                    s.owner = False
                elif change == "hold":
                    s.note_frames_held("privacy")
                    s.note_frames_held(None)
                elif change == "takeover":
                    t.agent.record_takeover("input")
                elif change == "discard":
                    s.ring.newest().meta["discarded"] = True
                t.show(SECOND)

            t.change_at("dial", mutate)
            await t.run()
            assert not t.peer.events(IMAGE) and not t.peer.events(TEXT) and not t.peer.events(GENERATE)
            t.assert_paused()

    asyncio.run(run())


@pytest.mark.parametrize(
    "problem", ["missing_meta", "window", "capture", "other_display", "stale", "unstable", "lost_target"]
)
def test_readonly_uncertain_replacement_stays_local(problem):
    async def run():
        async with _turn() as t:

            def change():
                t.show(SECOND)
                latest = t.session.ring.newest()
                if problem == "missing_meta":
                    latest.meta.pop("meta_received")
                elif problem == "window":
                    latest.meta["windows"] = [2]
                elif problem == "capture":
                    latest.meta["region"] = [1, 0, 1280, 800]
                elif problem == "other_display":
                    latest.meta["display"] = 2
                elif problem == "stale":
                    latest.t -= 90
                elif problem == "unstable":
                    t.show(FIRST)
                elif problem == "lost_target":
                    t.session.state.clear()

            t.change_at("dial", change)
            await t.run()
            assert not t.peer.events(IMAGE) and not t.peer.events(TEXT) and not t.peer.events(GENERATE)
            t.assert_paused()

    asyncio.run(run())


def test_readonly_change_during_reprepare_aborts_once():
    async def run():
        async with _turn() as t:
            t.change_at("dial", lambda: t.show(SECOND))
            scaled = []
            vision = t.agent._run_vision

            async def instrument(func, *args, **kwargs):
                result = await vision(func, *args, **kwargs)
                if "seq" in kwargs:
                    scaled.append(kwargs["seq"])
                    if kwargs["seq"] == 2:
                        t.show(FIRST)
                return result

            t.agent._run_vision = instrument
            await t.run()
            assert scaled == [1, 2]
            assert not t.peer.events(IMAGE) and not t.peer.events(GENERATE)
            t.assert_paused()

    asyncio.run(run())


@pytest.mark.parametrize("answer", [f"answer {ANSWER}\n", f"ask {ANSWER}\n", ANSWER, f"note {ANSWER}\ndone {ANSWER}\n"])
def test_readonly_interior_repaint_before_completion_rejects_reply_and_notes(answer):
    async def run():
        async with _turn() as t:
            t.peer.reply = answer
            t.change_at("response.done", lambda: t.show(_patch((630, 390, 671, 430))))
            await t.run()
            assert len(t.peer.events(GENERATE)) == 1
            assert not t.agent.context._note_log_tail
            t.assert_paused()

    asyncio.run(run())


def test_readonly_partial_request_is_not_replayed_into_the_next_task():
    async def run():
        async with _turn() as t:
            t.change_at(IMAGE, lambda: t.show(SECOND))
            await t.run()
            t.assert_paused()
            t.peer = _Peer()
            t.opens = 0
            await t.run("只读当前页面上的代号，不要操作。")
            t.peer.assert_image(SECOND)
            assert len(t.peer.events(GENERATE)) == 1
            assert QUESTION not in str(t.peer.sent)
            assert t.says()[-1] == ANSWER
            assert len(t.agent.context.dialogue_history) == 1
            assert not t.agent.context.recall_frame(1)

    asyncio.run(run())


def test_readonly_aborted_reply_preserves_last_completed_question_and_history():
    async def run():
        async with _turn() as t:
            await t.run()
            ctx = t.agent.context
            [first] = ctx._window_turns
            [dialogue] = ctx.dialogue_history
            previous_goal = ctx.primary_goal
            t.peer = _Peer()
            t.opens = 0
            t.change_at(GENERATE, lambda: t.show(SECOND))
            await t.run("只读当前页面上的代号，不要操作。")
            assert t.says() == [ANSWER]
            assert ctx._window_turns == [first]
            assert ctx.dialogue_history == [dialogue]
            assert ctx.primary_goal is previous_goal
            assert ctx.recall_frame(first.step_id).jpeg == first.frame.jpeg
            assert not ctx.recall_frame(first.step_id + 1)

    asyncio.run(run())


def test_readonly_abandoned_turn_cannot_remove_a_successors_goal_or_ask():
    async def run():
        async with _turn() as t:
            ctx = t.agent.context
            successor = []

            def replace_task():
                ctx.record_user_intent("another request", force_new_goal=True, persist=False)
                successor.append(ctx.start_turn(user_text="another request", frame=None))
                t.agent._pending_ask_options = ["another option"]
                t.agent._awaiting_ask_reply = True
                t.show(SECOND)

            t.change_at(GENERATE, replace_task)
            await t.run()
            assert ctx._window_turns == successor
            assert ctx.active_primary_goal_text == "another request"
            assert t.agent._pending_ask_options == ["another option"]
            assert t.agent._awaiting_ask_reply
            assert not t.says()
            assert not any(m["type"] == "error" for m in t.client.messages)

    asyncio.run(run())


@pytest.mark.parametrize("stage", ["dial", IMAGE, GENERATE])
def test_readonly_explicit_stop_sends_no_late_reply_or_error(stage):
    async def run():
        async with _turn() as t:
            t.change_at(stage, t.agent._cancel_event.set)
            await t.run()
            assert len(t.peer.events(IMAGE)) == int(stage != "dial")
            assert len(t.peer.events(GENERATE)) == int(stage == GENERATE)
            assert not t.says()
            assert not any(m["type"] == "error" for m in t.client.messages)
            assert not t.agent.context._window_turns
            assert not t.agent.context.dialogue_history
            assert not t.agent.context.active_primary_goal_text
            assert not t.agent._active_upload_frames

    asyncio.run(run())


def test_readonly_correctly_keeps_existing_slow_answer_outside_live_view():
    async def run():
        async with _turn() as t:

            async def local_slow(*args, **kwargs):
                return "synthetic long reply", "done"

            t.agent._try_slow_brain_qa = local_slow
            await t.agent.run_text_once(QUESTION)
            assert t.says() == ["synthetic long reply"]
            assert t.opens == 0
            assert t.agent.context.primary_goal.text == QUESTION
            assert t.agent.context.primary_goal.status == "done"

    asyncio.run(run())


@pytest.mark.parametrize("verb", ["click 500 500", "draw_circle 500 500 50", "inspect", "load_history 1"])
def test_readonly_new_source_cannot_reuse_or_dispatch_model_actions(verb):
    async def run():
        async with _turn() as t:
            t.change_at("dial", lambda: t.show(SECOND))
            t.peer.reply = f"{verb}\ndone {ANSWER}\n"
            await t.run()
            t.peer.assert_image(SECOND)
            assert len(t.peer.events(GENERATE)) == 1
            assert not any(m["type"] == "ink.draw" for m in t.client.messages)
            t.assert_paused()

    asyncio.run(run())


@pytest.mark.parametrize(
    "question", ["刚才的屏幕是什么意思？不要操作。", "请解释这个概念，不要操作。", "在页面里填写一个清单"]
)
def test_non_current_questions_and_action_turns_keep_original_selection(question):
    async def run():
        async with _turn() as t:
            t.change_at("dial", lambda: t.show(SECOND))
            await t.run(question)
            t.peer.assert_image(FIRST)
            assert len(t.peer.events(GENERATE)) == 1
            assert t.says() == [ANSWER]

    asyncio.run(run())


@pytest.mark.parametrize("reason", ["explicit_stop", "user_takeover"])
def test_readonly_real_session_stop_does_not_arm_a_followup_request(reason):
    async def run():
        async with _turn() as t:
            s = t.session
            spec = "qwen-direct:qwen3.8-omni-flash-realtime"
            s._qwen_text_scope = (spec, s.mode, s.voice_session_id, s.memory_on)
            started = asyncio.Event()
            receive = t.peer.recv

            async def response():
                if t.peer.events(GENERATE):
                    started.set()
                    await asyncio.Event().wait()
                return await receive()

            t.peer.recv = response
            job = await s.start_qwen_text(QUESTION, spec)
            await asyncio.wait_for(started.wait(), 5)
            await s.receive(
                json.dumps(
                    {
                        "type": "computer.input.nack",
                        "data": {"scope": "user-input", "reason": reason, "cmd_ids": []},
                    }
                )
            )
            assert job.done() and t.peer.closed
            assert s._resume_watchdog is None
            assert not t.agent.context._window_turns
            assert not t.agent.context.dialogue_history
            assert not t.says()
            assert not any(m["type"] == "error" for m in t.client.messages)
            assert len(t.peer.events(GENERATE)) == 1

    asyncio.run(run())


@pytest.mark.parametrize("stage", ["dial", "response.done"])
@pytest.mark.parametrize(
    "change", ["lossless", "held", "same_frame_meta", "wrong_clock", "session", "new_confirmation"]
)
def test_readonly_incomplete_or_revoked_evidence_is_rechecked_at_both_ends(stage, change):
    async def run():
        async with _turn() as t:
            s = t.session

            def mutate():
                if change == "lossless":
                    t.show(_patch((640, 400, 645, 407)))
                    s.ring.newest().meta.update(diff_tiles=[(528, 35, 200, 5, 7)], tile_rgb_diff_ratio=0.0)
                elif change == "held":
                    s.note_frames_held("privacy")
                elif change == "same_frame_meta":
                    s.ring.newest().meta["region"][0] += 1
                elif change == "wrong_clock":
                    t.show(SECOND)
                    s.ring.newest().meta["captured"] = 0.5
                elif change == "session":
                    s.voice_session_id = "another-session"
                elif change == "new_confirmation":
                    s._pending_confirms["new"] = "different task"

            t.change_at(stage, mutate)
            await t.run()
            if change == "lossless" and stage == "dial":
                [record] = t.agent.context._window_turns
                assert record.frame.seq == 2 and t.says() == [ANSWER]
            else:
                assert len(t.peer.events(IMAGE)) == int(stage == "response.done")
                assert len(t.peer.events(GENERATE)) == int(stage == "response.done")
                t.assert_paused()

    asyncio.run(run())


def test_readonly_delivery_does_not_archive_after_target_changes_while_client_accepts_it():
    async def run():
        async with _turn() as t:
            send = t.client.send

            async def consume(message):
                await send(message)
                if json.loads(message)["type"] == "say":
                    t.show(SECOND)

            t.client.send = consume
            await t.run()
            # The reply was valid on delivery. The awaited send must not authorize a later archive.
            assert t.says() == [ANSWER]
            assert not t.agent.context.dialogue_history
            assert not t.agent.context._window_turns
            assert not t.agent.context.history_frame_steps()
            assert not t.agent.context._pending
            assert not t.agent.context.store.list_tasks(prefix=t.agent.context._prefix)

    asyncio.run(run())


@pytest.mark.parametrize("stage", ["dial", GENERATE])
def test_unclassified_new_jpeg_is_never_treated_as_a_current_full_screen(stage):
    async def run():
        async with _turn() as t:
            t.session.capabilities.add("frame.inspect.region")

            def stage_jpeg():
                t.session.media(HEADER.pack(1, 2.0, 2) + SECOND)
                assert t.session.ring.newest().seq == 1
                assert 2 in t.session._pending_meta_frames

            t.change_at(stage, stage_jpeg)
            await t.run()
            assert len(t.peer.events(IMAGE)) == int(stage == GENERATE)
            assert len(t.peer.events(GENERATE)) == int(stage == GENERATE)
            t.assert_paused()

    asyncio.run(run())


@pytest.mark.parametrize("signal", [None, [], [0, 0, 1280, 800]])
@pytest.mark.parametrize("changed", [False, True])
def test_readonly_heartbeat_also_checks_pixels_instead_of_trusting_changed_rect(signal, changed):
    async def run():
        async with _turn() as t:

            def heartbeat():
                t.show(SECOND if changed else FIRST)
                if signal is not None:
                    t.session.ring.newest().meta["changed_rect"] = signal

            t.change_at(GENERATE, heartbeat)
            await t.run()
            if changed:
                t.assert_paused()
            else:
                assert t.says() == [ANSWER]
            t.peer.assert_image(FIRST)
            assert len(t.peer.events(GENERATE)) == 1

    asyncio.run(run())
