"""Unresolved speech can update temporary screen labels, without desktop input."""

import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("numpy")

from brain_host import as_brain_host  # noqa: E402
from freefall.stardive.dsl import DSLStreamParser, StreamActionEvent, parse_dsl_line  # noqa: E402
from test_fastbrain_speech_hold_bounds import Client, PausedReply, live, until  # noqa: E402

_FIXTURE = Path(__file__).resolve().parents[1] / "protocol/client-contract/live_ink_cases.json"
_INK = json.loads(_FIXTURE.read_text(encoding="utf-8"))
_LABEL, _CLEAR = _INK["lines"]
_TEXT_EVENT, _CLEAR_EVENT = [event["data"] for event in _INK["events"]]


class InkClient(Client):
    def __init__(self):
        super().__init__("success")
        self.session.capabilities = {"ink.norm1000"}
        self.ink = []

    async def send(self, raw):
        event = json.loads(raw)
        if event["type"] == "ink.draw":
            self.ink.append(event["data"])
        await super().send(raw)


async def open_mic(agent, mic, peer, request="看一下"):
    await mic.say(request)
    await peer.started.wait()
    await mic.feed(20)
    assert agent.holding_input()
    peer.send_delta.set()


@pytest.mark.parametrize("platform", ["macos", "windows"])
@pytest.mark.parametrize("mode", ["drive", "background"])
@pytest.mark.parametrize(
    "lines, expected",
    [([_LABEL], [_TEXT_EVENT]), ([_CLEAR], [_CLEAR_EVENT]), (_INK["lines"], [_TEXT_EVENT, _CLEAR_EVENT])],
)
def test_open_mic_delivers_exact_ink_messages(monkeypatch, platform, mode, lines, expected):
    async def run():
        as_brain_host(monkeypatch, platform)
        client = InkClient()
        client.session.platform = platform
        client.session.mode = mode
        peer = PausedReply("\n".join([*lines, "done 好", ""]))
        async with live(monkeypatch, [peer], client=client) as (agent, _, mic, _):
            await open_mic(agent, mic, peer)
            async with asyncio.timeout(1):
                await asyncio.shield(agent.turn)
            assert agent.holding_input()
            assert client.ink == expected
            assert client.answers == ["好"]
            assert not client.commands

    asyncio.run(run())


@pytest.mark.parametrize(
    "lines, retry, expected_shapes, start_during_label",
    [
        ([_LABEL], "done ", ["text"], False),
        ([_CLEAR], "answer ", ["clear"], False),
        (_INK["lines"], "", ["text", "clear"], False),
        (['里"', _CLEAR], "done ", ["text", "text", "clear"], True),
    ],
)
def test_speech_ink_cannot_substantiate_a_desktop_action(
    monkeypatch, lines, retry, expected_shapes, start_during_label
):
    async def run():
        request = "帮我点击右下角图标"
        claim = "已经帮你点击右下角图标了。"
        peer = PausedReply("\n".join([*lines, f"done {claim}", ""]), f"{retry}{claim}\n")
        if start_during_label:
            peer._turns[0].extra = [{"type": "response.text.delta", "delta": 'draw_label 100 200 "这'}]
        async with live(monkeypatch, [peer], client=InkClient()) as (agent, client, mic, _):
            if start_during_label:
                handle = agent._handle_stream_event

                async def speak_after_preview(ev, *args, **kwargs):
                    await handle(ev, *args, **kwargs)
                    if ev.kind == "delta" and not agent.holding_input():
                        assert client.ink[0]["params"]["text"] == "这"
                        await mic.feed(20)

                monkeypatch.setattr(agent, "_handle_stream_event", speak_after_preview)
                await mic.say(request)
                await peer.started.wait()
                peer.send_delta.set()
            else:
                await open_mic(agent, mic, peer, request)
            async with asyncio.timeout(1):
                await asyncio.shield(agent.turn)
            assert agent.holding_input() and not client.commands
            assert [item["shape"] for item in client.ink] == expected_shapes
            assert agent.stats["draws_emitted"] == expected_shapes.count("text")
            assert peer._turn == 2
            assert client.answers == ["本轮未实际执行任何桌面操作，屏幕未发生变化。请确认当前页面或换种说法重试。"]
            assert not agent.context._dialogue_history

    asyncio.run(run())


@pytest.mark.parametrize("verdict", ["complete", "cancelled", "stale_after_filler"])
def test_open_mic_never_previews_an_unfinished_label(monkeypatch, verdict):
    async def run():
        peer = PausedReply('里"\ndone 好\n' if verdict != "cancelled" else "")
        peer._turns[0].extra = [{"type": "response.text.delta", "delta": 'draw_label 100 200 "这'}]
        if verdict == "cancelled":
            peer._turns[0].status = "cancelled"
        peer.send_done.clear()
        async with live(monkeypatch, [peer], client=InkClient()) as (agent, client, mic, _):
            await mic.say("看一下")
            await peer.started.wait()
            await mic.feed(20)
            # Pause consumption after the prefix, before the closing quote and newline.
            paused = asyncio.Event()
            resume = asyncio.Event()
            handle = agent._handle_stream_event

            async def pause_delta(ev, *args, **kwargs):
                await handle(ev, *args, **kwargs)
                if ev.kind == "delta" and not paused.is_set():
                    paused.set()
                    await resume.wait()

            monkeypatch.setattr(agent, "_handle_stream_event", pause_delta)
            peer.send_delta.set()
            try:
                async with asyncio.timeout(1):
                    await paused.wait()
                assert agent.holding_input() and not client.ink
                if verdict == "stale_after_filler":
                    client.frame(2)
                    client.session.ring.newest().meta["windows"] = [2]
                    mic.text = "嗯"
                    agent.flush_audio()
                    await agent.duplex.events.join()
                    await until(lambda: not agent.holding_input())
            finally:
                resume.set()
                peer.send_done.set()
            async with asyncio.timeout(1):
                await asyncio.shield(agent.turn)
            if verdict == "complete":
                assert client.ink == [_TEXT_EVENT]
            else:
                assert all(event == _CLEAR_EVENT for event in client.ink)
            assert not client.commands

    asyncio.run(run())


@pytest.mark.parametrize(
    "following",
    [
        "click 500 500",
        "type example",
        "key Enter",
        "timed_keys right:0:400",
        'ui {"preset":"countdown","duration_s":10,"on_finish":{"name":"finish"}}',
        "confirm_allow",
        "quit_self",
        "draw_box 10 20 40 50",
        "draw_ink 100 100 200 200",
        'callout 100 200 "说明"',
        'vfs_patch {"path":"draft","old":"a","new":"b"}',
        "drag 100 200 300 400",
        "copy 100 100 100 100",
    ],
)
def test_label_cannot_release_next_action_and_takeover_retires_it(monkeypatch, following):
    async def run():
        assert parse_dsl_line(following) is not None
        peer = PausedReply(f"{_LABEL}\n{following}\ndone 不应出现\n")
        async with live(monkeypatch, [peer], client=InkClient()) as (agent, client, mic, _):
            waiting = asyncio.Event()
            original = agent.wait_for_speech

            async def observe():
                if asyncio.current_task() is agent.turn and agent.holding_input():
                    waiting.set()
                await original()

            monkeypatch.setattr(agent, "wait_for_speech", observe)
            await open_mic(agent, mic, peer)
            async with asyncio.timeout(1):
                await waiting.wait()
            assert client.ink == [_TEXT_EVENT]
            assert not client.commands and not client.answers and not agent.stats["vfs_ops"]
            await agent.takeover()
            assert client.ink == [_TEXT_EVENT, _CLEAR_EVENT]
            assert not client.commands and not client.answers and not agent.stats["vfs_ops"]

    asyncio.run(run())


@pytest.mark.parametrize("change", ["held", "recovered", "scope", "discarded", "window", "foreground", "stopped"])
def test_changed_target_rejects_late_speech_label(monkeypatch, change):
    async def run():
        peer = PausedReply(f"{_LABEL}\ndone 不应出现\n")
        async with live(monkeypatch, [peer], client=InkClient()) as (agent, client, mic, _):
            s = client.session
            s.state = {"frontmost_app": "First", "frontmost_bundle": "test.first"}
            await mic.say("看一下")
            await peer.started.wait()
            await mic.feed(20)
            old = agent.turn
            if change in {"held", "recovered"}:
                s.note_frames_held("secure")
                if change == "recovered":
                    s.note_frames_held(None)
                    client.frame(2)
            elif change == "scope":
                s.display += 1
            elif change == "discarded":
                s.ring.newest().meta["discarded"] = True
            elif change == "window":
                client.frame(2)
                s.ring.newest().meta["windows"] = [2]
            elif change == "foreground":
                s.state = {"frontmost_app": "Second", "frontmost_bundle": "test.second"}
            else:
                await agent.takeover("stop")
            peer.send_delta.set()
            async with asyncio.timeout(1):
                await until(old.done)
            assert all(event == _CLEAR_EVENT for event in client.ink)
            assert not client.commands and "不应出现" not in client.answers

    asyncio.run(run())


def test_filler_resumes_one_click_without_replaying_pixel_label_or_clear(monkeypatch):
    async def run():
        peer = PausedReply(f"{_LABEL}\nclear\nclick 500 500\n", "done 好\n")
        client = InkClient()
        client.session.capabilities = set()
        async with live(monkeypatch, [peer], client=client) as (agent, _, mic, _):
            await open_mic(agent, mic, peer)
            async with asyncio.timeout(1):
                await until(lambda: len(client.ink) == 2)
            label, clear = client.ink
            assert label["params"] == {"x": 64, "y": 80, "text": "这里"}
            assert label["frame_seq"] == 1 and "coord_space" not in label
            assert clear == _CLEAR_EVENT
            assert not client.commands and agent.holding_input()
            mic.text = "嗯"
            agent.flush_audio()
            await agent.duplex.events.join()
            await until(agent.turn.done)
            assert client.ink == [label, clear]
            assert client.commands == ["click 320 200"] and client.answers == ["好"]

    asyncio.run(run())


@pytest.mark.parametrize("text", ["停", "改成右边"])
def test_barge_in_retracts_a_label_without_releasing_the_click(monkeypatch, text):
    async def run():
        peer = PausedReply(f"{_LABEL}\nclick 500 500\n", "done 已更正\n")
        async with live(monkeypatch, [peer], client=InkClient()) as (agent, client, mic, _):
            await open_mic(agent, mic, peer)
            old = agent.turn
            async with asyncio.timeout(1):
                await until(lambda: bool(client.ink))
            assert client.ink == [_TEXT_EVENT] and not client.commands
            mic.text = text
            agent.flush_audio()
            await agent.duplex.events.join()
            await until(old.done)
            if text != "停":
                await until(lambda: agent.turn is not old and agent.turn.done())
                assert client.answers == ["已更正"]
            assert client.ink == [_TEXT_EVENT, _CLEAR_EVENT]
            assert not client.commands

    asyncio.run(run())


def test_unrecognized_and_malformed_lines_cannot_clear_or_draw():
    parser = DSLStreamParser()
    for line in ("clear content", "clear app", "clear_all", "draw_label 100 200", "draw_label 9999 100 x"):
        assert parse_dsl_line(line) is None
        assert not any(e.kind == "ready" for e in parser.feed(line + "\n"))


@pytest.mark.parametrize("status", ["cancelled", "failed", "incomplete", "completed"])
def test_late_model_status_retires_only_invalidated_labels(monkeypatch, status):
    async def run():
        peer = PausedReply(f"{_LABEL}\ndone 好\n")
        peer._turns[0].status = status
        peer.send_done.clear()
        async with live(monkeypatch, [peer], client=InkClient()) as (agent, client, mic, _):
            await open_mic(agent, mic, peer)
            async with asyncio.timeout(1):
                await until(lambda: bool(client.ink))
            assert client.ink == [_TEXT_EVENT]
            peer.send_done.set()
            async with asyncio.timeout(1):
                await asyncio.shield(agent.turn)
            assert agent.holding_input()
            assert client.ink == ([_TEXT_EVENT] if status == "completed" else [_TEXT_EVENT, _CLEAR_EVENT])
            assert ("好" in client.answers) == (status == "completed")
            assert not client.commands

    asyncio.run(run())


def test_unknown_or_inconsistent_parser_events_stay_behind_the_hold():
    from freefall.live.qwen_direct import _speech_overlay_event
    from freefall.stardive.dsl import ActionCommand

    for event in (
        StreamActionEvent("begin", 1, "future_input"),
        StreamActionEvent("delta", 1, "clear", delta="app"),
        StreamActionEvent("ready", 1, "draw_label"),
        StreamActionEvent("ready", 1, "clear", command=parse_dsl_line("click 100 200")),
        StreamActionEvent("ready", 1, "clear", command=ActionCommand("clear", {"app": True}, raw="clear")),
        StreamActionEvent("ready", 1, "draw_label", command=ActionCommand("draw_label", raw="draw_label 100")),
        StreamActionEvent("cancelled", 1, "draw_label", reason="parse_rejected"),
    ):
        assert not _speech_overlay_event(event)


@pytest.mark.parametrize("platform", ["macos", "windows"])
@pytest.mark.parametrize(
    "case, expected",
    [
        ("lost_socket", _INK["interrupted_after_label"]),
        ("timeout", ["text", "clear"]),
        ("explicit_clear", ["text", "clear"]),
        ("empty", []),
        ("rejected", []),
        ("rejected_second", ["text", "clear"]),
        ("lost_clear", ["text"]),
        ("newer_overlay", ["text", "text"]),
        ("lost_owner", ["text"]),
        ("scope", ["text", "clear"]),
    ],
)
def test_speech_cleanup_only_retracts_its_own_visible_label(monkeypatch, platform, case, expected):
    async def run():
        as_brain_host(monkeypatch, platform)
        client = InkClient()
        client.session.platform = platform
        lines = [] if case == "empty" else [_LABEL]
        if case == "explicit_clear":
            lines.append(_CLEAR)
        if case == "rejected_second":
            lines.append(_LABEL)
        peer = PausedReply("\n".join([*lines, "done 好", ""]))
        async with live(monkeypatch, [peer], client=client) as (agent, _, mic, _):
            emit, stream = client.session.emit, agent.duplex.stream
            calls = 0

            async def count_clear(kind, /, **data):
                nonlocal calls
                if kind == "ink.draw" and data.get("shape") == "clear":
                    calls += 1
                    if case == "lost_clear":
                        raise OSError("synthetic disconnect")
                await emit(kind, **data)

            monkeypatch.setattr(client.session, "emit", count_clear)
            if case.startswith("rejected"):
                draw = agent._draw_overlay

                async def reject(*args, **kwargs):
                    if case == "rejected_second" and not client.ink:
                        return await draw(*args, **kwargs)
                    return False

                monkeypatch.setattr(agent, "_draw_overlay", reject)

            async def fault(*args, **kwargs):
                source = stream(*args, **kwargs)
                try:
                    async for delta in source:
                        yield delta
                        if case == "scope":
                            client.session.note_frames_held("secure")
                            return
                        if case == "newer_overlay":
                            await client.session.emit("ink.draw", shape="text", params={"text": "下一轮"})
                        if case == "lost_owner":
                            agent._active_turn = asyncio.create_task(asyncio.Event().wait())
                        if case == "timeout":
                            raise TimeoutError("synthetic read timeout")
                        raise OSError("synthetic disconnect after delta")
                finally:
                    await source.aclose()

            if case == "lost_socket":
                recv = peer.recv

                async def disconnect():
                    raw = await recv()
                    if json.loads(raw)["type"] == "response.done":
                        raise OSError("synthetic read failed")
                    return raw

                monkeypatch.setattr(peer, "recv", disconnect)
            else:
                monkeypatch.setattr(agent.duplex, "stream", fault)
            try:
                await open_mic(agent, mic, peer)
                async with asyncio.timeout(2):
                    await asyncio.shield(agent.turn)
                assert [event["shape"] for event in client.ink] == expected
                assert calls == int("clear" in expected or case == "lost_clear")
                assert not client.commands and not agent._busy
            finally:
                if case == "lost_owner" and agent._active_turn is not None and agent._active_turn is not agent.turn:
                    agent._active_turn.cancel()
                    await asyncio.gather(agent._active_turn, return_exceptions=True)
                    agent._active_turn = agent.turn

    asyncio.run(run())
