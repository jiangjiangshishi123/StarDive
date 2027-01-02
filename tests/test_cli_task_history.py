"""One-shot CLI requests share a database, not a task's notes."""

import sqlite3
from contextlib import closing

import pytest

from freefall import cli
from freefall.providers.fake import FakeProvider
from freefall.tasks import TaskStore
from test_voice_local import _fake_capture


def run_request(monkeypatch, tmp_path, title, script, *, max_turns=3):
    from freefall.act.quartz import RecordingBackend

    _fake_capture(monkeypatch)
    planner = script if isinstance(script, FakeProvider) else FakeProvider(script=script)
    monkeypatch.setattr("freefall.providers.get_provider", lambda *_: planner)
    monkeypatch.setattr("freefall.act.backend.live_backend", lambda: RecordingBackend())
    cfg = cli.Config(
        provider="ollama:scripted",
        decider="fake",
        data_dir=str(tmp_path),
        runs_dir=str(tmp_path / "runs"),
        max_turns=max_turns,
    )
    monkeypatch.setattr(cli, "load_config", lambda *_: cfg)
    assert cli.main(["run", "--yes-live", "--text", title]) == 0
    return [call["messages"][-1].content for call in planner.calls]


def test_unverified_cli_request_stays_local_until_explicit_reactivation(monkeypatch, tmp_path):
    from freefall.act.quartz import RecordingBackend

    _fake_capture(monkeypatch)
    cfg = cli.Config(
        provider="ollama:scripted",
        decider="local",
        data_dir=str(tmp_path),
        runs_dir=str(tmp_path / "runs"),
    )
    monkeypatch.setattr(cli, "load_config", lambda *_: cfg)
    monkeypatch.setattr("freefall.act.backend.live_backend", lambda: RecordingBackend())
    path = tmp_path / "tasks.sqlite"
    for title in ("first draft", "second draft", "independent job"):
        planner = FakeProvider(script='done "reported only"\n')
        monkeypatch.setattr("freefall.providers.get_provider", lambda *_, model=planner: model)
        assert cli.main(["run", "--yes-live", "--text", title]) == 1
        (call,) = planner.calls
        prompt = call["messages"][-1].content
        assert f"[active] {title}" in prompt
        with closing(TaskStore(path)) as store:
            assert store.active() is None
            assert store.summary() == "none"
            assert all(t.status == "queued" and t.title not in prompt for t in store.list() if t.title != title)
            assert store.db.execute(
                "SELECT task_id, text FROM history WHERE kind='task_unverified' ORDER BY id"
            ).fetchall() == [(t.id, "") for t in store.list()]
    with closing(TaskStore(path)) as store:
        store.activate(1)
        assert store.summary() == "#1 [active] first draft"
        store.add("later", activate=True)
        assert store.summary() == "#1 [queued] first draft\n#4 [active] later"


@pytest.mark.parametrize("takeover", ["other_request", "reactivate", "revision", "finish"])
def test_late_unverified_result_cannot_retire_the_new_owner(tmp_path, takeover):
    path = tmp_path / "tasks.sqlite"
    with closing(TaskStore(path, session="first")) as first, closing(TaskStore(path, session="second")) as second:
        original = first.add("old", activate=True)
        pending = first.add("intentionally queued")
        first.note("retain this note", original.id)
        if takeover == "other_request":
            second.add("new", activate=True)
        elif takeover == "finish":
            second.done(original.id)
        else:
            second.activate(original.id, revision="revised" if takeover == "revision" else None)
        other = second.active()
        first.finish_unverified(original)
        assert other == second.active()
        assert first.notes(original.id) == ["retain this note"]
        assert f"#{pending.id} [queued] intentionally queued" in first.summary()
        if takeover == "other_request":
            assert "old" not in second.summary()
            assert "#3 [active] new" in second.summary()
        elif takeover == "finish":
            assert first.get(original.id).status == "done"
        else:
            assert f"#1 [active] {other.title}" in first.summary()
        assert first.db.execute("SELECT count(*) FROM history WHERE kind='task_unverified'").fetchone()[0] == int(
            takeover == "other_request"
        )


@pytest.mark.parametrize("trigger", ["RAISE(ABORT, 'marker failed')", "RAISE(IGNORE)"])
def test_unverified_marker_is_atomic_and_reactivation_survives_a_reopen(tmp_path, trigger):
    path = tmp_path / "tasks.sqlite"
    with closing(TaskStore(path, session="first")) as first, closing(TaskStore(path, session="second")) as second:
        original = first.add("old", activate=True)
        later = first.add("later")
        assert "old" in second.summary()
        second.finish_unverified(original)
        first.finish_unverified(later)
        assert first.active() == original and "later" in first.summary()
        first.db.execute(f"""
            CREATE TEMP TRIGGER reject_marker BEFORE INSERT ON history
            WHEN NEW.kind='task_unverified' BEGIN SELECT {trigger}; END
        """)
        with pytest.raises(sqlite3.IntegrityError):
            first.finish_unverified(original)
        assert not first.db.in_transaction
        assert second.active() == original and "old" in second.summary()
        first.db.execute("DROP TRIGGER reject_marker")
        first.finish_unverified(original)
        first.finish_unverified(original)
        assert first.summary() == second.summary() == "#2 [queued] later"
        second.log("event", "unrelated", original.id)
        assert "old" not in first.summary()
        assert first.db.execute("SELECT count(*) FROM history WHERE kind='task_unverified'").fetchone() == (1,)
        second.activate(original.id, revision="recover")
        assert first.summary() == "#1 [active] recover\n#2 [queued] later"
    with closing(TaskStore(path)) as again:
        assert again.summary() == "#1 [active] recover\n#2 [queued] later"


def test_unverified_summary_only_scans_new_history_after_first_read(tmp_path):
    with closing(TaskStore(tmp_path / "tasks.sqlite", session="first")) as store:
        old = store.add("retired", activate=True)
        store.finish_unverified(old)
        store.add("new", activate=True)
        store.db.executemany(
            "INSERT INTO history (task_id, session, kind, text, created) VALUES (1, 'first', 'event', '', ?)",
            ((i,) for i in range(2000)),
        )
        store.db.commit()
        assert store.summary() == "#2 [active] new"
        store.log("event", "unrelated", old.id)
        store.db.set_progress_handler(lambda: 1, 1000)
        assert store.summary() == "#2 [active] new"


def test_new_request_never_uses_the_previous_task_for_notes(monkeypatch, tmp_path):
    run_request(monkeypatch, tmp_path, "first job", 'note "blue sample"\ndone "finished"\n')
    prompts = run_request(monkeypatch, tmp_path, "second job", 'note "green sample"\ndone "finished"\n')
    assert "blue sample" not in prompts[0] and "first job" not in prompts[0]
    assert "[active] second job" in prompts[0]
    with closing(TaskStore(tmp_path / "tasks.sqlite")) as store:
        assert [(t.title, t.status) for t in store.list()] == [("first job", "done"), ("second job", "done")]
        assert store.notes(1) == ["blue sample"]
        assert store.notes(2) == ["green sample"]


def test_another_cli_process_cannot_redirect_a_pending_note(monkeypatch, tmp_path):
    class Overlap(FakeProvider):
        async def stream(self, *args, **kwargs):
            if not self.calls:
                # Another CLI request starts while this one awaits its first response.
                with closing(TaskStore(tmp_path / "tasks.sqlite")) as other:
                    other.add("parallel job", activate=True)
                    other.note("parallel note")
            async for chunk in super().stream(*args, **kwargs):
                yield chunk

    planner = Overlap(script=['note "my note"\n', 'done "ok"\n'])
    prompts = run_request(monkeypatch, tmp_path, "my job", planner)
    assert "my note" in prompts[1] and "parallel note" not in prompts[1]
    with closing(TaskStore(tmp_path / "tasks.sqlite")) as store:
        assert store.notes(1) == ["my note"] and store.notes(2) == ["parallel note"]
        assert store.get(1).status == "done" and store.active().id == 2


def test_a_job_that_runs_during_startup_does_not_duplicate_the_request(monkeypatch, tmp_path):
    from freefall.brain import Brain

    run = Brain.run

    async def run_after_other_job(self, task):
        with closing(TaskStore(tmp_path / "tasks.sqlite")) as other:
            job = other.add("parallel job", activate=True)
            other.done(job.id)
        return await run(self, task)

    monkeypatch.setattr(Brain, "run", run_after_other_job)
    prompts = run_request(monkeypatch, tmp_path, "my job", 'done "ok"\n')
    assert "[active] my job" in prompts[0]
    with closing(TaskStore(tmp_path / "tasks.sqlite")) as store:
        assert [(t.title, t.status) for t in store.list()] == [("my job", "done"), ("parallel job", "done")]


def test_an_unfinished_task_can_be_explicitly_reactivated(monkeypatch, tmp_path):
    run_request(monkeypatch, tmp_path, "unfinished", 'note "old note"\n', max_turns=1)
    prompts = run_request(monkeypatch, tmp_path, "new job", ["task activate 1\n", 'note "follow up"\ndone "ok"\n'])
    assert "[queued] unfinished" in prompts[0] and "old note" not in prompts[0]
    assert "[active] unfinished" in prompts[1] and "old note" in prompts[1]
    with closing(TaskStore(tmp_path / "tasks.sqlite")) as store:
        assert store.active().id == 1 and store.get(2).status == "done"
        assert store.notes(1) == ["old note", "follow up"]


def test_explicit_task_done_does_not_load_all_notes_or_log_completion_twice(monkeypatch, tmp_path):
    with closing(TaskStore(tmp_path / "tasks.sqlite")) as store:
        previous = store.add("previous")
        store.note("old note")
        store.done(previous.id)
    prompts = run_request(monkeypatch, tmp_path, "new job", ["task done 2\n", 'done "finished"\n'])
    assert "old note" not in prompts[1]
    with closing(TaskStore(tmp_path / "tasks.sqlite")) as store:
        rows = store.db.execute("SELECT task_id FROM history WHERE kind='task_done' ORDER BY id").fetchall()
        assert rows == [(1,), (2,)]


def test_newly_active_task_gets_its_own_note(monkeypatch, tmp_path):
    script = 'task done 1\ntask add "follow up"\nnote "review later"\ndone "ok"\n'
    run_request(monkeypatch, tmp_path, "new job", script)
    with closing(TaskStore(tmp_path / "tasks.sqlite")) as store:
        assert store.active().title == "follow up"
        assert store.notes(1) == [] and store.notes(2) == ["review later"]


def test_task_changes_and_standalone_log_each_commit_once(tmp_path):
    path = tmp_path / "tasks.sqlite"
    with closing(TaskStore(path)) as store, closing(sqlite3.connect(path)) as reader:
        statements = []
        store.db.set_trace_callback(statements.append)
        for action, kind in (
            (lambda: store.add("job"), "task_add"),
            (lambda: store.activate(1), "task_activate"),
            (lambda: store.done(1), "task_done"),
            (lambda: store.log("event", "text", 1), "event"),
        ):
            statements.clear()
            action()
            assert statements.count("COMMIT") == 1, kind
            assert reader.execute("SELECT kind, task_id FROM history ORDER BY id DESC LIMIT 1").fetchone() == (kind, 1)


@pytest.mark.parametrize("action", ["add", "activate", "done"])
def test_history_failure_rolls_back_task_changes(action):
    with closing(TaskStore()) as store:
        active = store.add("current")
        queued = store.add("next")
        before = store.db.execute("SELECT * FROM tasks ORDER BY id").fetchall()
        store.db.execute("""
            CREATE TRIGGER reject_history BEFORE INSERT ON history
            BEGIN SELECT RAISE(ABORT, 'history failed'); END
        """)
        with pytest.raises(sqlite3.IntegrityError):
            if action == "add":
                store.add("new", activate=True)
            elif action == "activate":
                store.activate(queued.id, revision="revised")
            else:
                store.done(active.id)
        assert store.db.execute("SELECT * FROM tasks ORDER BY id").fetchall() == before
        assert not store.db.in_transaction
