"""Offline regressions for scoped tails, forward-only consolidation and session idleness."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from freefall.config import Config
from freefall.server.session import Session
from freefall.stardive.agent_os.context_view import ContextViewBuilder
from freefall.stardive.agent_os.conversation import ConversationCoordinator
from freefall.stardive.agent_os.models import TaskRecord
from freefall.stardive.agent_os.store import AgentOSStore


@pytest.fixture
def coord():
    with closing(AgentOSStore()) as store:
        store.upsert_matter(matter_id="A", title="Alpha")
        store.upsert_matter(matter_id="B", title="Beta")
        yield ConversationCoordinator(store, conversation_id="current")


def _event(store, kind="fact_update", *, matter="A", conversation="current", **payload):
    event = store.append_event(
        conversation_id=conversation, matter_id=matter, task_id=None, kind=kind, source="synthetic", payload=payload
    )
    assert event is not None
    return event.seq


def _views(coord):
    builder = ContextViewBuilder(coord)
    return builder.build_fast_brain_view(query_text="修订"), builder.build_longform_view(query_text="修订")


def _brief(coord):
    task = TaskRecord(task_id="T", matter_id="A", goal="修订", status="queued")
    return ContextViewBuilder(coord).build_slow_brain_view(task=task, raw_utterance="修订", intent_hint="")


@pytest.mark.parametrize("count", [1, 59, 60, 61, 120, 199, 200, 201])
def test_latest_facts_after_summary_are_ordered_and_bounded(coord, count):
    coord.set_current_matter("A")
    store = coord.store
    covered = _event(store, fact="already covered")
    assert store.update_matter_summary(
        "A", "initial", covered_seq=covered, expected_privacy_epoch=store.privacy_epoch()
    )
    expected = []
    for i in range(count):
        fact = f"revision-{i:03d}"
        seq = _event(store, fact=fact)
        expected.append(f"[最新事实 seq={seq}] {fact}")
    for _ in range(64):
        _event(store, "visual_drift_notice", note="unrelated")
        _event(store, matter="B", fact="other matter")
    fast, long = _views(coord)
    brief = _brief(coord)
    for view in (fast, long, brief):
        assert view.immediate_facts == tuple(expected[-60:])
    assert fast.prompt_tail_block.endswith("\n".join(expected[-10:]))
    assert long.context_block.endswith("\n".join(expected[-12:]))
    assert brief.summary_covered_seq == covered
    assert brief.brief_text.endswith("\n".join(expected[-60:]))


def test_latest_correction_and_withdrawal_follow_evidence(coord):
    coord.set_current_matter("A")
    for _ in range(61):
        _event(coord.store, fact="obsolete")
    _event(coord.store, "verified_edit_diff", summary="corrected")
    _event(coord.store, "action_evidence", action_summary="draft", evidence_state="unknown")
    _event(coord.store, "artifact_registered", ref="v2", title="replacement")
    coord.ingest_user_input("报价改为待定，撤回上一版。", explicit_matter_id="A")
    for view in (*_views(coord), _brief(coord)):
        edits = view.immediate_facts[-4:]
        assert "corrected" in edits[0]
        assert "draft -> unknown" in edits[1]
        assert "replacement" in edits[2]
        assert "撤回上一版" in edits[3]


@pytest.mark.parametrize("matter", ["A", None])
def test_recent_exchanges_filter_before_limiting(coord, matter):
    coord.set_current_matter(matter)
    expected = []
    for i in range(25):
        _event(coord.store, "user_input", matter="B", raw_text="unrelated")
        seq = _event(coord.store, "user_input", matter=matter, raw_text=f"question-{i}")
        expected.append((seq, "user", f"question-{i}"))
        seq = _event(coord.store, "assistant_reply", matter=matter, text=f"answer-{i}")
        expected.append((seq, "assistant", f"answer-{i}"))
    for _ in range(35):
        _event(coord.store, "user_input", matter="B", raw_text="other matter")
        _event(coord.store, "user_input", matter=matter, conversation="elsewhere", raw_text="other session")
        _event(coord.store, "user_input", matter="A" if matter is None else None, raw_text="wrong scope")
        _event(coord.store, "action_evidence", matter=matter, action_summary="non-dialogue")
    fast, long = _views(coord)
    for view, limit in ((fast, 8), (long, 10)):
        assert [(e["seq"], e["role"], e["text"]) for e in view.recent_exchanges] == expected[-limit:]


def _session(tmp_path, cold_store=None):
    cfg = Config(provider="fake", decider="local", stt="none")
    cfg.data_dir = str(tmp_path)
    session = Session(cfg)
    coord = session.ensure_agent_os(cold_store=cold_store, start_scheduler=False)
    session.set_memory("", enabled=True)
    coord.store.upsert_matter(matter_id="A", title="Alpha")
    return session


def test_finished_job_allows_forward_batches_without_force(tmp_path):
    async def run():
        session = _session(tmp_path)
        try:
            store = session.agent_os_store
            expected = [_event(store, fact=f"fact-{i}") for i in range(401)]
            pages = []

            def summarize(title, previous, events):
                pages.append([e["seq"] for e in events])
                return f"batch-{len(pages)}"

            session.consolidator._summarize_fn = summarize
            session.job = asyncio.create_task(asyncio.sleep(0))
            await session.job
            assert not session.turn_busy()
            scheduler = session.consolidator_scheduler
            for last in (199, 399, 400):
                assert await scheduler.run_once() == 1
                assert store.get_matter("A").summary_covered_seq == expected[last]
            assert await scheduler.run_once() == 0
            assert pages == [expected[:200], expected[200:400], expected[400:]]
        finally:
            await session.close()

    asyncio.run(run())


@pytest.mark.parametrize("state", ["job", "live", "queued", "acting", "stopping", "slow", "disabled"])
def test_unavailable_session_does_not_consolidate(tmp_path, state):
    async def run():
        session = _session(tmp_path)
        pending = asyncio.create_task(asyncio.Event().wait())
        try:
            _event(session.agent_os_store, fact="pending")

            def unexpected(*args):
                pytest.fail("summary attempted while session unavailable")

            session.consolidator._summarize_fn = unexpected
            if state == "job":
                session.job = pending
            elif state == "live":
                session.live = SimpleNamespace(_active_turn=pending)
            elif state == "queued":
                session.live = SimpleNamespace(_has_queued_task=lambda: True)
            elif state == "slow":
                session._active_slow_brain_task = object()
            elif state == "disabled":
                session.set_memory("", enabled=False)
            else:
                setattr(session, state, True)
            assert await session.consolidator_scheduler.run_once() == 0
        finally:
            session.live = session.job = session._active_slow_brain_task = None
            session.acting = session.stopping = False
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
            await session.close()

    asyncio.run(run())


def test_one_upper_bound_excludes_events_appended_between_reads(coord, monkeypatch):
    coord.set_current_matter("A")
    store = coord.store
    _event(store, fact="first")
    cutoff = _event(store, "user_input", raw_text="initial")
    latest = store.latest_seq

    def append_after_cutoff(**kwargs):
        seq = latest(**kwargs)
        _event(store, fact="late")
        _event(store, "assistant_reply", text="late")
        return seq

    with monkeypatch.context() as patch:
        patch.setattr(store, "latest_seq", append_after_cutoff)
        view = ContextViewBuilder(coord).build_fast_brain_view(query_text="修订")
    assert view.state_seq == cutoff
    assert "late" not in view.prompt_tail_block
    assert [e["seq"] for e in view.recent_exchanges] == [cutoff]
    fast, long = _views(coord)
    for view in (fast, long):
        assert "late" in view.immediate_facts[-1]
        assert view.recent_exchanges[-1]["text"] == "late"


@pytest.mark.parametrize("failure", ["read", "corrupt"])
def test_failed_tail_read_does_not_replay_summary_or_log_contents(coord, monkeypatch, caplog, failure):
    coord.set_current_matter("A")
    store = coord.store
    assert store.update_matter_summary("A", "outdated", covered_seq=0, expected_privacy_epoch=store.privacy_epoch())
    _event(store, fact="withdrawn")

    def unavailable(row):
        raise sqlite3.OperationalError("synthetic-private-marker")

    if failure == "read":
        monkeypatch.setattr(store, "_row_to_event", unavailable)
    else:
        with store.db:
            store.db.execute("UPDATE os_events SET payload_enc = ?", ("synthetic-private-marker",))
    fast, long = _views(coord)
    brief = _brief(coord)
    for view in (fast, long, brief):
        assert not view.immediate_facts
        assert "outdated" not in str(view)
    assert "synthetic-private-marker" not in caplog.text


def test_finished_job_cannot_create_a_new_provider_request(tmp_path, monkeypatch):
    async def run():
        session = _session(tmp_path)
        try:
            store = session.agent_os_store
            seq = _event(store, fact="local-only")

            async def forbidden(*args):
                pytest.fail("finished job must not enable a provider call")

            monkeypatch.setattr(session.consolidator, "_summarize_with_deepseek", forbidden)
            session.job = asyncio.create_task(asyncio.sleep(0))
            await session.job
            assert await session.consolidator_scheduler.run_once() == 1
            assert store.get_matter("A").summary_covered_seq == seq
            assert "local-only" in store.get_matter("A").summary_md
        finally:
            await session.close()

    asyncio.run(run())


@pytest.mark.parametrize("change", ["disabled", "re-enabled", "detached", "busy", "cancelled"])
def test_inflight_summary_invalidated_before_write_or_next_matter(tmp_path, change):
    async def run():
        session = _session(tmp_path)
        store = session.agent_os_store
        store.upsert_matter(matter_id="B", title="Beta")
        _event(store, fact="first")
        _event(store, matter="B", fact="second")
        entered, resume = asyncio.Event(), asyncio.Event()
        calls = []

        async def summarize(title, previous, events):
            calls.append(title)
            entered.set()
            await resume.wait()
            return "stale"

        session.consolidator._summarize_fn = summarize
        task = asyncio.create_task(session.consolidator_scheduler.run_once())
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
            if change in ("disabled", "re-enabled"):
                session.set_memory("", enabled=False)
                if change == "re-enabled":
                    session.set_memory("", enabled=True)
            elif change == "detached":
                session.detach_agent_os_store(store.cold_store)
            elif change == "busy":
                session.acting = True
            else:
                task.cancel()
            resume.set()
            if change == "cancelled":
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                assert await task == 0
            assert len(calls) == 1
            assert all(m.summary_covered_seq == 0 for m in store.list_matters())
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            session.acting = False
            await session.close()
            if change == "detached":
                store.close()

    asyncio.run(run())


@pytest.mark.parametrize("change", ["disabled", "switched", "closed", "purging"])
def test_session_history_respects_lifetime_without_losing_current_task(tmp_path, change):
    from freefall.stardive.agent_os.models import RuleScope
    from freefall.stardive.context import ColdMemoryStore

    async def run():
        with closing(ColdMemoryStore(":memory:", encrypt=False)) as cold:
            session = _session(tmp_path, cold)
            coord = session.coordinator
            store, views = coord.store, session.context_views
            try:
                coord.set_current_matter("A")
                coord.ingest_user_input("报价改为待定", explicit_matter_id="A")
                task = TaskRecord(task_id="T", matter_id="A", goal="active goal", status="running")
                store.upsert_task(task)
                store.upsert_rule(scope_kind=RuleScope.TASK, scope_id="T", rule_key="format", value="active constraint")
                assert views.build_fast_brain_view(query_text="修订").immediate_facts
                if change == "disabled":
                    session.set_memory("", enabled=False)
                elif change == "switched":
                    session.detach_agent_os_store(cold)
                    session.ensure_agent_os(start_scheduler=False)
                elif change == "closed":
                    await session.close()
                else:
                    session._pending_fastbrain_purge = True
                fast = views.build_fast_brain_view(query_text="修订")
                long = views.build_longform_view(query_text="修订")
                brief = views.build_slow_brain_view(task=task, raw_utterance="修订", intent_hint="")
                assert not fast.recent_exchanges and not long.recent_exchanges
                assert not any(v.immediate_facts for v in (fast, long, brief))
                if change == "disabled":
                    assert fast.task_deltas[0]["task_id"] == "T"
                    assert "active goal" in brief.brief_text
                    assert "active constraint" in brief.brief_text
            finally:
                session._pending_fastbrain_purge = False
                if change != "closed":
                    await session.close()

    asyncio.run(run())


def test_local_digest_keeps_latest_correction_visible_after_consolidation(tmp_path):
    async def run():
        session = _session(tmp_path)
        try:
            store = session.agent_os_store
            session.coordinator.set_current_matter("A")
            session.job = asyncio.create_task(asyncio.sleep(0))
            await session.job
            scheduler = session.consolidator_scheduler
            _event(store, fact="")
            assert await scheduler.run_once() == 0
            assert store.get_matter("A").summary_covered_seq == 0
            _event(store, fact="首条约束")
            for batch in range(3):
                for i in range(60):
                    _event(store, fact=f"revision-{i} " + "报价待确认 " * 38)
                correction = f"撤回上一版-{batch}"
                seq = _event(store, fact=correction)
                assert await scheduler.run_once() == 1
                assert await scheduler.run_once() == 0
                matter = store.get_matter("A")
                assert matter.summary_covered_seq == seq
                fast, long = _views(session.coordinator)
                for summary, limit in (
                    (matter.summary_md, 8000),
                    (fast.prompt_tail_block.split("事项摘要：\n")[-1], 800),
                    (long.context_block.split("事项背景：\n")[-1], 1200),
                ):
                    assert len(summary) <= limit
                    assert summary.count("首条约束") == summary.count(correction) == 1
                    assert summary.index("首条约束") < summary.index(correction)
                    assert summary.count("\n…\n") <= 1
        finally:
            await session.close()

    asyncio.run(run())


def test_original_idle_path_keeps_provider_scope_and_redaction(tmp_path, monkeypatch, caplog):
    async def run():
        session = _session(tmp_path)
        try:
            session.coordinator.set_current_matter("A")
            store = session.agent_os_store
            seq = _event(store, fact="密码是 synthetic-private-marker")
            _event(store, matter="B", fact="unrelated")
            seen = []

            async def local_double(title, existing, events):
                seen.extend(events)
                return "synthetic summary"

            monkeypatch.setattr(session.consolidator, "_summarize_with_deepseek", local_double)
            assert session.job is None
            assert await session.consolidator_scheduler.run_once() == 1
            assert [e["seq"] for e in seen] == [seq]
            assert seen[0]["payload"]["fact"] == "[redacted_secret]"
            assert "synthetic-private-marker" not in caplog.text
        finally:
            await session.close()

    asyncio.run(run())
