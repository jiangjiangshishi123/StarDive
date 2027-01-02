"""Exercise explicit fast-brain storage with a real Session and temporary SQLite files."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import brain_host
import pytest
from test_qwen_live_text_input import _make_session, _send, _StubAdapter

from freefall.live.qwen_direct import QwenDirectLiveAgent
from freefall.providers import chatgpt
from freefall.stardive import context
from freefall.stardive.context import ColdMemoryStore

_CASES = json.loads(
    (Path(__file__).parents[1] / "protocol/client-contract/explicit_memory_pause_cases.json").read_text(
        encoding="utf-8"
    )
)


def _session(monkeypatch, tmp_path):
    monkeypatch.setattr(chatgpt, "find_codex", lambda: None)
    monkeypatch.delenv("STARDIVE_MEMORY_DB", raising=False)
    s, _ = _make_session(monkeypatch)
    s.cfg.data_dir = str(tmp_path / "data")
    return s


def _agent(s, db_path, scope=None):
    s.live = QwenDirectLiveAgent(s, adapter=_StubAdapter([]), db_path=db_path, scope_key=scope)
    return s.live


def _rows(db):
    return {
        name: db.execute(f"SELECT * FROM {name} ORDER BY rowid").fetchall()
        for name in (
            "tasks",
            "files",
            "history_items",
            "history_blobs",
            "os_meta",
            "os_matters",
            "os_tasks",
            "os_events",
            "os_artifacts",
            "os_memory_rules",
            "os_engine_runs",
        )
    }


@pytest.mark.parametrize("platform", _CASES["platforms"])
@pytest.mark.parametrize("source", _CASES["sources"])
@pytest.mark.parametrize("case", _CASES["cases"], ids=lambda case: case["id"])
def test_explicit_pause_and_resume(monkeypatch, tmp_path, case, source, platform):
    async def run():
        brain_host.as_brain_host(monkeypatch, platform)
        s = _session(monkeypatch, tmp_path)
        s.platform = platform
        path = tmp_path / "saved.sqlite"
        if source == "STARDIVE_MEMORY_DB":
            monkeypatch.setenv(source, str(path))
            arg, scope = None, None
        else:
            arg, scope = path, "custom"
        await _send(s, "memory.set", **_CASES["resumed"])
        agent = _agent(s, arg, scope)
        await agent.start()
        try:
            agent.context.queue_goal("OldGoal", "active")
            agent.context.queue_note("OldNote")
            agent.context.queue_dialogue_turn(user_text="OldQuestion", assistant_text="OldReply")
            await agent.context.writes.join()
            s.agent_os_store.update_user_profile(role_summary="OldProfile")
            original = _rows(agent.context.store.db)
            prefix = agent.context._prefix
            agent.context.queue_goal("Queued", "active")
            await _send(s, "memory.set", **_CASES["paused"])
            if case["new_agent"]:
                await agent.close()
            saved = path.read_bytes()
            opens = []
            connect = sqlite3.connect

            def observe(target, *args, **kwargs):
                if str(target) != ":memory:":
                    opens.append(str(target))
                return connect(target, *args, **kwargs)

            monkeypatch.setattr(sqlite3, "connect", observe)
            if case["new_agent"]:
                agent = _agent(s, arg, scope)
                await agent.start()
                assert agent.context.store.path == ":memory:"
                assert s.agent_os_store.cold_store is agent.context.store
                # Even state introduced directly into this transient store must stay there.
                s.agent_os_store.upsert_matter(matter_id="temp", title="PrivateMatter")
                s.coordinator.set_current_matter("temp")
                s.coordinator.ingest_user_input("PrivateEvent")
                s.agent_os_store.update_user_profile(role_summary="PrivateProfile")
            assert not agent.context.primary_goal and not agent.context.dialogue_history
            agent.context.queue_goal("PrivateGoal", "active")
            agent.context.queue_note("PrivateNote")
            await agent.context.writes.join()
            generation = agent.context.generation
            agent.context.queue_goal("StillQueued", "active")
            assert not opens and path.read_bytes() == saved
            await _send(s, "memory.set", **_CASES["resumed"])
            await agent.context.writes.join()
            assert opens == [str(path)] * case["resume_opens"]
            assert agent.context.store.path == str(path) and not agent._managed_disk_db
            assert agent.context._prefix == prefix and agent.context._persistence_enabled
            assert s.agent_os_store.cold_store is agent.context.store
            assert s.coordinator.current_matter_id != "temp"
            assert s.agent_os_store.get_user_profile().role_summary == "OldProfile"
            assert agent.context.active_primary_goal_text == "OldGoal"
            assert "OldReply" in agent.context.recent_dialogue_block()
            assert "OldNote" in agent.context.live_snapshot()
            agent.context.queue_goal("LateGoal", "active", generation=generation)
            agent.context.queue_note("LateNote", generation=generation)
            agent.context.queue_dialogue_turn(user_text="LateQuestion", generation=generation)
            await agent.context.writes.join()
            assert _rows(agent.context.store.db) == original
            for title in ("AfterResume", "NextEnabled"):
                agent.context.queue_goal(title, "active")
                await agent.context.writes.join()
                s.set_memory("", enabled=False)
                agent.context.queue_goal("OffAgain", "active")
                s.set_memory("", enabled=True)
                assert agent.context.active_primary_goal_text == title
                assert "Private" not in agent.context.live_snapshot()
            assert opens == [str(path)] * case["resume_opens"]
        finally:
            await agent.close()

    asyncio.run(run())


def test_disabled_start_uses_no_disk_or_key_until_enabled(monkeypatch, tmp_path):
    async def run():
        s = _session(monkeypatch, tmp_path)
        path = tmp_path / "new" / "saved.sqlite"
        other = tmp_path / "other.sqlite"
        monkeypatch.setenv("STARDIVE_MEMORY_DB", str(path))
        s.set_memory("", enabled=False)
        with monkeypatch.context() as mp:
            mp.setattr(context, "load_or_create_local_key", lambda: pytest.fail("paused storage requested a key"))
            agent = _agent(s, None)
        try:
            assert agent.context.store.path == ":memory:" and not path.parent.exists()
            agent.context.queue_goal("Private", "active")
            monkeypatch.setenv("STARDIVE_MEMORY_DB", str(other))
            s.set_memory("", enabled=True)
            assert agent.context.store.path == str(path) and not other.exists()
            assert not agent.context.store.list_tasks()
            assert not agent.context.writes.qsize()
        finally:
            await agent.close()

    asyncio.run(run())


@pytest.mark.parametrize("blocker", ["pending", "active", "open", "key", "read", "dialogue"])
def test_failed_or_pending_resume_never_imports_transient_work(monkeypatch, tmp_path, blocker):
    async def run():
        s = _session(monkeypatch, tmp_path)
        path = tmp_path / "saved.sqlite"
        with closing(ColdMemoryStore(path, encrypt=True)) as store:
            store.upsert_task("custom/voice_goal", "Saved", "active", scope="custom/")
        s.set_memory("", enabled=False)
        agent = _agent(s, path, "custom")
        await agent.start()
        try:
            agent.context.queue_goal("Private", "active")
            with monkeypatch.context() as mp:
                if blocker in ("pending", "active"):
                    mp.setattr(
                        s, "_pending_fastbrain_purge" if blocker == "pending" else "_fastbrain_purge_active", True
                    )
                elif blocker == "key":

                    def no_key():
                        raise context.KeychainUnavailableError("synthetic")

                    mp.setattr(context, "load_or_create_local_key", no_key)
                elif blocker == "open":

                    def fail_open(*args, **kwargs):
                        raise OSError("synthetic")

                    mp.setattr(sqlite3, "connect", fail_open)
                else:
                    read = ColdMemoryStore.read_file_with_ts

                    def fail_read(store, name):
                        if blocker == "read" or name.endswith(context.DIALOGUE_VFS_PATH):
                            raise sqlite3.OperationalError("synthetic")
                        return read(store, name)

                    mp.setattr(ColdMemoryStore, "read_file_with_ts", fail_read)
                s.set_memory("", enabled=True)
                assert agent.context.store.path == ":memory:"
                agent.context.queue_goal("DuringFailure", "active")
                await agent.context.writes.join()
            agent.refresh_user_context()
            assert agent.context.active_primary_goal_text == "Saved"
            assert agent.context.store.path == str(path)
            assert agent.context.store.list_tasks(prefix="custom/")[0]["title"] == "Saved"
            assert not agent.context.store.list_files(include_internal=True)
        finally:
            await agent.close()

    asyncio.run(run())


@pytest.mark.parametrize("legacy", [False, True])
def test_explicit_clear_while_paused_keeps_other_scope(monkeypatch, tmp_path, legacy):
    async def run():
        s = _session(monkeypatch, tmp_path)
        path = tmp_path / "saved.sqlite"
        s.set_memory("", enabled=True)
        original = _agent(s, path, "own")
        original.context.store.upsert_task("own/voice_goal", "Mine", "active", scope="own/")
        original.context.store.upsert_task("other/voice_goal", "Other", "active", scope="other/")
        s.agent_os_store.update_user_profile(role_summary="Previous")
        s.set_memory("", enabled=False)
        await original.close()
        agent = _agent(s, path, "own")
        await agent.start()
        try:
            if legacy:
                s.set_memory("")
            else:
                s.set_memory("", enabled=False, clear=True)
            s.set_memory("", enabled=True)
            await asyncio.gather(*s._live_writes)
            await agent.context.writes.join()
            assert not agent.context.store.list_tasks(prefix="own/")
            assert agent.context.store.list_tasks(prefix="other/")[0]["title"] == "Other"
            assert not s.agent_os_store.get_user_profile().role_summary
            assert agent.context._persistence_enabled
            agent.context.queue_goal("AfterClear", "active")
            await agent.context.writes.join()
            assert agent.context.store.list_tasks(prefix="own/")[0]["title"] == "AfterClear"
        finally:
            await agent.close()

    asyncio.run(run())


def test_no_explicit_choice_and_memory_override_keep_legacy_behavior(monkeypatch, tmp_path):
    async def run():
        s = _session(monkeypatch, tmp_path)
        path = tmp_path / "legacy.sqlite"
        assert s._client_memory_enabled is None and not s.memory_on
        agent = _agent(s, path)
        assert agent.context.store.path == str(path)
        await agent.close()
        s.set_memory("", enabled=False)
        monkeypatch.setenv("STARDIVE_MEMORY_DB", str(path))
        ram = _agent(s, ":memory:")
        s.set_memory("", enabled=True)
        assert ram.context.store.path == ":memory:"
        await ram.close()

    asyncio.run(run())


@pytest.mark.parametrize("changed", ["unbound", "file", "scope", "directory", "environment"])
def test_paused_clear_rejects_unconfirmed_target(monkeypatch, tmp_path, caplog, changed):
    async def run():
        s = _session(monkeypatch, tmp_path)
        path = tmp_path / "saved.sqlite"
        if changed != "unbound":
            s.set_memory("", enabled=True)
            original = _agent(s, path, "own")
            original.context.store.upsert_task("own/voice_goal", "Saved", "active", scope="own/")
            s.set_memory("", enabled=False)
            await original.close()
        else:
            with closing(ColdMemoryStore(path, encrypt=True)) as external:
                external.upsert_task("own/voice_goal", "External", "active", scope="own/")
            s.set_memory("", enabled=False)
        monkeypatch.setenv("STARDIVE_MEMORY_DB", str(path))
        agent = _agent(s, None, "other" if changed == "scope" else "own")
        try:
            if changed == "file":
                path.rename(tmp_path / "original.sqlite")
                with closing(ColdMemoryStore(path, encrypt=True)) as other:
                    other.upsert_task("own/voice_goal", "Other", "active", scope="own/")
            if changed == "directory":
                s.cfg.data_dir = str(tmp_path / "other")
            if changed == "environment":
                monkeypatch.setenv("STARDIVE_MEMORY_DB", str(tmp_path / "unknown.sqlite"))
            before = path.read_bytes()
            s.set_memory("", enabled=False, clear=True)
            await asyncio.gather(*s._live_writes)
            s.set_memory("", enabled=True)
            assert path.read_bytes() == before
            assert agent.context.store.path == ":memory:" and not agent.context.primary_goal
            assert "fastbrain_explicit_memory_clear_failed" in caplog.text
            assert not (tmp_path / "unknown.sqlite").exists()
        finally:
            await agent.close()

    asyncio.run(run())


def test_pending_clear_on_held_explicit_store_blocks_resume(monkeypatch, tmp_path):
    async def run():
        import threading

        s = _session(monkeypatch, tmp_path)
        path = tmp_path / "saved.sqlite"
        s.set_memory("", enabled=True)
        agent = _agent(s, path, "own")
        await agent.start()
        entered, release = threading.Event(), threading.Event()
        try:
            agent.context.queue_goal("OldGoal", "active")
            await agent.context.writes.join()
            s.set_memory("", enabled=False)
            purge_scope = ColdMemoryStore.purge_scope
            calls = []

            def observed(store, prefix, **kw):
                if store.path == str(path):
                    calls.append(prefix)
                    entered.set()
                    assert release.wait(5)
                return purge_scope(store, prefix, **kw)

            monkeypatch.setattr(ColdMemoryStore, "purge_scope", observed)
            s.set_memory("", enabled=False, clear=True)
            assert await asyncio.to_thread(entered.wait, 3)
            s.set_memory("", enabled=True)
            assert not agent.context._persistence_enabled
            agent.context.queue_goal("PendingGoal", "active")
            release.set()
            await asyncio.wait_for(agent.context.writes.join(), timeout=5)
            assert calls == ["own/"]
            assert not agent.context.primary_goal and not agent.context.store.list_tasks()
            agent.context.queue_goal("AfterClear", "active")
            await agent.context.writes.join()
            assert agent.context.store.list_tasks(prefix="own/")[0]["title"] == "AfterClear"
        finally:
            release.set()
            await agent.close()

    asyncio.run(run())


def test_paused_clear_without_running_event_loop(monkeypatch, tmp_path):
    s = _session(monkeypatch, tmp_path)
    path = tmp_path / "saved.sqlite"
    s.set_memory("", enabled=True)
    original = _agent(s, path, "scope")
    original.context.store.upsert_task("scope/voice_goal", "Saved", "active", scope="scope/")
    s.set_memory("", enabled=False)
    asyncio.run(original.close())
    agent = _agent(s, path, "scope")
    try:
        s.set_memory("", enabled=False, clear=True)
        assert agent.context.store.path == ":memory:"
        s.set_memory("", enabled=True)
        assert agent.context.store.path == str(path)
        assert not agent.context.store.list_tasks()
    finally:
        asyncio.run(agent.close())


def test_failed_paused_clear_blocks_replacement_agent_until_explicit_retry(monkeypatch, tmp_path):
    async def run():
        s = _session(monkeypatch, tmp_path)
        path = tmp_path / "saved.sqlite"
        s.set_memory("", enabled=True)
        original = _agent(s, path, "scope")
        original.context.store.upsert_task("scope/voice_goal", "Saved", "active", scope="scope/")
        s.set_memory("", enabled=False)
        await original.close()
        agent = _agent(s, path, "scope")
        try:
            with monkeypatch.context() as mp:
                purge = ColdMemoryStore.purge_scope

                def fail_clear(store, *args, **kwargs):
                    if store.path == str(path):
                        raise sqlite3.OperationalError("busy")
                    return purge(store, *args, **kwargs)

                mp.setattr(ColdMemoryStore, "purge_scope", fail_clear)
                s.set_memory("", enabled=False, clear=True)
                await asyncio.gather(*s._live_writes)
            s.set_memory("", enabled=True)
            assert agent.context.store.path == ":memory:"
            await agent.close()
            agent = _agent(s, path, "scope")
            assert agent.context.store.path == ":memory:" and not agent.context.primary_goal
            with closing(ColdMemoryStore(path, encrypt=True)) as before:
                assert before.list_tasks(prefix="scope/")[0]["title"] == "Saved"
            s.set_memory("", enabled=True, clear=True)
            await asyncio.gather(*s._live_writes)
            assert agent.context.store.path == str(path)
            assert not agent.context.store.list_tasks()
        finally:
            await agent.close()

    asyncio.run(run())


@pytest.mark.parametrize("fault", ["checkpoint", "dialogue", "long_term", "agent_os"])
def test_partial_restore_keeps_old_file_intact(monkeypatch, tmp_path, fault):
    async def run():
        s = _session(monkeypatch, tmp_path)
        path = tmp_path / "saved.sqlite"
        s.set_memory("", enabled=True)
        original = _agent(s, path, "scope")
        original.context.store.upsert_task("scope/voice_goal", "Saved", "active", scope="scope/")
        files = {
            "checkpoint": context.CHECKPOINT_VFS_PATH,
            "dialogue": context.DIALOGUE_VFS_PATH,
            "long_term": context.LONG_TERM_MEMORY_VFS_PATH,
        }
        if fault in files:
            original.context.store.write_file("scope/" + files[fault], "{", redact=False)
        before = _rows(original.context.store.db)
        s.set_memory("", enabled=False)
        await original.close()
        agent = _agent(s, path, "scope")
        await agent.start()
        try:
            attach = s.ensure_agent_os

            def fail_attach(**kwargs):
                if kwargs["cold_store"].path == str(path):
                    raise RuntimeError("synthetic")
                return attach(**kwargs)

            if fault == "agent_os":
                monkeypatch.setattr(s, "ensure_agent_os", fail_attach)
            s.set_memory("", enabled=True)
            assert agent.context.store.path == ":memory:" and not agent.context.primary_goal
            agent.context.queue_goal("Private", "active")
            await agent.context.writes.join()
            with closing(ColdMemoryStore(path, encrypt=True)) as preserved:
                assert _rows(preserved.db) == before
        finally:
            await agent.close()

    asyncio.run(run())


@pytest.mark.parametrize("replacement", [True, False])
def test_deferred_clear_never_initializes_a_changed_file(monkeypatch, tmp_path, replacement):
    async def run():
        s = _session(monkeypatch, tmp_path)
        path = tmp_path / "saved.sqlite"
        s.set_memory("", enabled=True)
        original = _agent(s, path, "scope")
        original.context.store.upsert_task("scope/voice_goal", "Saved", "active", scope="scope/")
        s.set_memory("", enabled=False)
        await original.close()
        agent = _agent(s, path, "scope")
        try:
            # The async worker cannot run until the next event-loop yield.
            s.set_memory("", enabled=False, clear=True)
            moved = tmp_path / "moved.sqlite"
            path.rename(moved)
            if replacement:
                path.write_bytes(b"unrelated")
            await asyncio.gather(*s._live_writes)
            s.set_memory("", enabled=True)
            assert agent.context.store.path == ":memory:"
            if replacement:
                assert path.read_bytes() == b"unrelated"
            else:
                assert not path.exists()
            with closing(ColdMemoryStore(moved, encrypt=True)) as check:
                assert check.list_tasks(prefix="scope/")[0]["title"] == "Saved"
        finally:
            await agent.close()

    asyncio.run(run())
