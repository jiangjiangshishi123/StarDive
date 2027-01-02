"""A delegated task should report its outcome once, including after Stop.

Closing the Live session still ends the job silently. All inputs are simulated.
"""

import asyncio
import json

import pytest

from freefall.live.agent import LiveAgent
from freefall.live.fake import FakeLiveBackend
from freefall.providers.fake import FakeProvider

from test_live import local_session


class Notes(FakeLiveBackend):
    def __init__(self):
        super().__init__(script=[])
        self.texts = []

    async def send_text(self, text):
        self.texts.append(text)
        await super().send_text(text)


async def delegated(monkeypatch, script, ack=False, *, task="draft notes", decider="local", client=None):
    """A Live session that delegated a task to a planner running `script`.
    The client leaves commands waiting for their acknowledgement, unless
    `ack`: then it accepts each one."""
    monkeypatch.setattr("freefall.server.session.get_provider", lambda *_: FakeProvider(script=script))
    s, _ = local_session()
    s.cfg.decider = decider
    sent = asyncio.Event()

    async def emit(kind, **data):
        if client is not None:
            client(s, kind, data)
        if kind == "computer.commands":
            sent.set()
            if ack:
                results = [dict(cmd_id=c["cmd_id"], at=1, ok=True) for c in data["cmds"]]
                reply = json.dumps(dict(type="computer.command.results", data=dict(results=results)))
                asyncio.get_running_loop().call_soon(lambda: asyncio.ensure_future(s.receive(reply)))

    s.local, s.emit, s.ws = False, emit, object()
    backend = Notes()
    agent = LiveAgent(s, backend, None, None)
    s.live = agent
    r = await agent.tool_task("delegate", task)
    assert r["ok"], r
    # Its watcher: the agent's only task (in `tasks` before this fix).
    (watcher,) = set(getattr(agent, "delegates", ())) | agent.tasks
    return s, agent, backend, r["task_id"], watcher, sent


async def note_of(watcher, backend):
    await asyncio.wait_for(asyncio.gather(watcher, return_exceptions=True), 2)
    assert len(backend.texts) == 1, backend.texts  # one note, sent once
    return backend.texts[0]


@pytest.mark.parametrize("how", ["stop", "dismiss", "re-activate another"])
def test_the_ended_note_comes_after_a_stop_from_outside_live(monkeypatch, how):
    async def run():
        s, agent, backend, task_id, watcher, sent = await delegated(monkeypatch, "wait 100\n")
        try:
            await asyncio.wait_for(sent.wait(), 2)
            # A running delegate keeps frames at the fast rate.
            assert agent.frame_gap() < agent.idle_gap_s
            if how == "stop":
                await s.stop()  # the app's Esc, MCP stop, a spoken stop
            elif how == "dismiss":
                await s.receive(json.dumps(dict(type="task.dismiss", data=dict(task_id=task_id))))
            else:
                other = s.tasks.add("file the receipts")
                await s.receive(json.dumps(dict(type="task.activate", data=dict(task_id=other.id))))
            text = await note_of(watcher, backend)
            assert text.startswith(f"[StarDive note] Delegated task #{task_id} ended (stopped)"), text
            assert s.describe(s.tasks.get(task_id))["state"] == "stopped"
            assert watcher.done() and not agent.tasks
        finally:
            await s.close()

    asyncio.run(run())


def test_the_live_model_own_stop_also_gets_the_note(monkeypatch):
    from freefall.live.base import LiveEvent

    async def run():
        s, agent, backend, task_id, watcher, sent = await delegated(monkeypatch, "wait 100\n")
        try:
            await asyncio.wait_for(sent.wait(), 2)
            await agent._on_event(LiveEvent("tool_call", call_id="stop", name="task", args={"op": "stop"}))
            await asyncio.gather(*agent.tasks, return_exceptions=True)
            assert backend.results == [("task", {"ok": True})]
            text = await note_of(watcher, backend)
            assert f"#{task_id} ended (stopped)" in text, text
        finally:
            await s.close()

    asyncio.run(run())


@pytest.mark.parametrize("draft", [None, "Other text", "Meeting notes"], ids=["claim", "wrong-draft", "draft"])
def test_control_a_natural_end_sends_the_note(monkeypatch, draft):
    from freefall.commands import parse_line
    from test_server import frame
    from test_voice_local import fixture_decider

    received, errors = [], []
    editor = ""

    def client(session, kind, data):
        nonlocal editor
        if kind == "error":
            errors.append(data)
        if kind == "computer.commands":
            for cmd in data["cmds"]:
                received.append(cmd["line"])
                command = parse_line(cmd["line"])
                if command.verb == "type":
                    editor += command.args["text"]
                    session.media(frame(2, "gray", (1280, 831)))

    task = 'draft notes containing "Meeting notes"' if draft is not None else "draft notes"
    decider = fixture_decider(monkeypatch, task, (lambda _: editor == "Meeting notes") if draft is not None else None)
    script = (f'type "{draft}"\n' if draft is not None else "") + 'done "drafted"\n'

    async def run():
        s, agent, backend, task_id, watcher, _ = await delegated(
            monkeypatch, script, ack=True, task=task, decider=decider, client=client
        )
        try:
            text = await note_of(watcher, backend)
            assert received == script.splitlines()
            assert editor == (draft or "")
            state = s.describe(s.tasks.get(task_id))["state"]
            if draft == "Meeting notes":
                assert state == "done" and errors == []
                assert text == f"[StarDive note] Delegated task #{task_id} ended (done): drafted", text
            else:
                assert state == "stopped"
                (error,) = errors
                assert error["code"] == "unverified" and error["task_id"] == task_id
                assert ("step_done returned no verdict" if draft is None else "did not confirm") in error["message"]
                assert text == f"[StarDive note] Delegated task #{task_id} ended (stopped): Not verified: drafted", text
            assert watcher.done() and not agent.tasks
        finally:
            await s.close()

    asyncio.run(run())


def test_control_closing_live_still_ends_the_delegated_job_without_a_note(monkeypatch):
    async def run():
        s, agent, backend, task_id, watcher, sent = await delegated(monkeypatch, "wait 100\n")
        job = s.job
        try:
            await asyncio.wait_for(sent.wait(), 2)
            await s.live_stop()
            await asyncio.wait({job}, timeout=2)
            assert job.cancelled() and watcher.cancelled()
            assert backend.texts == []
            assert s.describe(s.tasks.get(task_id))["state"] == "stopped"
            assert s.current is None and not s.turn_busy()
        finally:
            await s.close()

    asyncio.run(run())
