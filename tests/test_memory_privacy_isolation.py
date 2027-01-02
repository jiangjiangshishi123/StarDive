"""Tests for Personal Agent memory isolation, crash-safe USER.md purge, head+tail digests, and SlowBrainHost revoke."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

from freefall.config import Config
from freefall.server.session import Session
from freefall.stardive.agent_os.context_view import ContextViewBuilder
from freefall.stardive.agent_os.conversation import ConversationCoordinator
from freefall.stardive.agent_os.memory_scope import _LOCAL_DIGEST, DeepSeekMemoryConsolidator, summary_excerpt
from freefall.stardive.agent_os.models import TaskRecord
from freefall.stardive.agent_os.store import AgentOSStore
from freefall.stardive.context import ColdMemoryStore
from freefall.stardive.engines.host import ActiveSlowBrainRun, SlowBrainHost
from freefall.stardive.engines.native.preflight import PreFlightAlignment


def test_summary_excerpt_preserves_first_constraint_and_newest_revisions(tmp_path: Path):
    cold = ColdMemoryStore(":memory:")
    store = AgentOSStore(cold, markdown_dir=tmp_path / "md")
    try:
        lines = [f"- 事实更新：第 {i} 条约束与变更记录详情" for i in range(1, 60)]
        lines[0] = "- 事实更新：最高优先级原始约束：全篇保持客观简洁中文"
        lines[-1] = "- 事实更新：最新修订：第 5 页补加 2027 Q1 营收对比表"
        digest = _LOCAL_DIGEST + "\n".join(lines)

        excerpt = summary_excerpt(digest, 360)
        assert len(excerpt) <= 360
        assert excerpt.startswith(_LOCAL_DIGEST)
        assert "最高优先级原始约束" in excerpt
        assert "第 5 页补加 2027 Q1 营收对比表" in excerpt
        assert "\n…\n" in excerpt

        # Also verify ContextViewBuilder uses summary_excerpt instead of blind prefix truncation.
        coord = ConversationCoordinator(store)
        matter = store.upsert_matter(matter_id="M-sum", title="年度复盘")
        store.update_matter_summary(
            matter.matter_id,
            digest,
            covered_seq=60,
            expected_privacy_epoch=store.privacy_epoch(),
        )
        builder = ContextViewBuilder(coord)
        fb = builder.build_fast_brain_view(query_text="继续整理", matter_id=matter.matter_id)
        assert "最高优先级原始约束" in fb.prompt_tail_block
        assert "第 5 页补加 2027 Q1 营收对比表" in fb.prompt_tail_block

        # Deterministic offline fallback digest inside DeepSeekMemoryConsolidator preserves head + tail too.
        cons = DeepSeekMemoryConsolidator(store, model_spec="deepseek:deepseek-chat", config=Config(stt="none"))
        fallback = asyncio.run(
            cons._summarize_with_deepseek(
                matter.title,
                digest,
                [{"seq": 61, "kind": "fact_update", "source": "user", "payload": {"fact": "补充结论页"}}],
            )
        )
        assert fallback.startswith(_LOCAL_DIGEST)
        assert "最高优先级原始约束" in fallback
        assert "补充结论页" in fallback
    finally:
        cold.close()


def test_user_md_atomic_purge_crash_recovery_and_epoch_anti_resurrection(tmp_path: Path):
    md_dir = tmp_path / "agent_os_md"
    cold = ColdMemoryStore(":memory:")
    store = AgentOSStore(cold, markdown_dir=md_dir)
    try:
        profile = store.update_user_profile(
            role_summary="AI 基础设施架构师",
            work_domains=("Agent OS", "桌面自动化"),
            style_preferences=("先说结论", "少废话"),
        )
        assert profile is not None
        user_md = store.user_profile_markdown_path()
        assert user_md is not None and user_md.exists()
        saved_old_md = user_md.read_text(encoding="utf-8")
        assert f"<!-- privacy_epoch: {profile.privacy_epoch} -->" in saved_old_md

        # Seed a stale temporary file next to USER.md to verify cleanup removes leftovers too.
        leftover_tmp = md_dir / "USER.md.stale.tmp"
        leftover_tmp.write_text("stale", encoding="utf-8")

        new_epoch = store.purge_all(purge_cold_store=False)
        assert new_epoch > profile.privacy_epoch
        assert not user_md.exists()
        assert not leftover_tmp.exists()
        assert not any(p.name.startswith(".purge-") for p in md_dir.iterdir())
        assert store.get_user_profile().role_summary == ""

        # Simulate an external backup/sync tool restoring the old USER.md from before purge:
        # privacy_epoch fence MUST reject resurrection and delete the stale file!
        user_md.write_text(saved_old_md, encoding="utf-8")
        resurrected = store.get_user_profile(import_markdown=True)
        assert resurrected.role_summary == ""
        assert resurrected.privacy_epoch == new_epoch
        assert not user_md.exists()

        # Simulate crash mid-purge: pending_purge_epoch > 0 while USER.md still sits on disk.
        user_md.write_text("# 个人画像（USER.md）\n\n- 身份：崩溃残留角色\n", encoding="utf-8")
        with store._lock, store.db:
            store.db.execute(
                "INSERT INTO os_meta (key, value) VALUES ('pending_purge_epoch', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(new_epoch),),
            )
        store._complete_pending_purge_if_needed()
        assert not user_md.exists()
        assert store.get_user_profile().role_summary == ""
    finally:
        cold.close()


def test_session_only_memory_disabled_isolates_user_profile_and_preflight(tmp_path: Path):
    md_dir = tmp_path / "agent_os_md"
    cold = ColdMemoryStore(":memory:")
    store = AgentOSStore(cold, markdown_dir=md_dir)
    try:
        store.update_user_profile(
            role_summary="产品总监",
            work_domains=("SaaS",),
            style_preferences=("极简数据风",),
        )
        coord = ConversationCoordinator(store)
        store.upsert_matter(matter_id="M-secret", title="机密客户Q4方案")
        coord.register_artifact(
            artifact_id="A1",
            matter_id="M-secret",
            artifact_type="pptx",
            title="机密客户汇报稿",
            location=str(tmp_path / "secret.pptx"),
        )
        pf = PreFlightAlignment()

        # Normal mode (allow_history=True) surfaces scope confirmation with prior matter & profile.
        dec_normal = pf.evaluate("帮我做一份产品汇报PPT", coordinator=coord, allow_history=True)
        assert dec_normal.action == "confirm_scope"
        assert "机密客户Q4方案" in dec_normal.question

        # Temporary / memory-disabled mode (allow_history=False) MUST leak zero profile, matter, or artifact data.
        assert store.get_user_profile(allow_history=False).role_summary == ""
        dec_isolated = pf.evaluate("帮我做一份产品汇报PPT", coordinator=coord, allow_history=False)
        assert dec_isolated.action == "proceed"
        assert dec_isolated.reason == "session_only_no_history"
        assert dec_isolated.resolved_matter_id is None
        assert dec_isolated.style_hint == ""
        assert "机密客户" not in dec_isolated.question

        # Bare topic prompt still asks for topic without exposing history.
        dec_bare = pf.evaluate("做个PPT", coordinator=coord, allow_history=False)
        assert dec_bare.action == "clarify_required"
        assert dec_bare.reason == "bare_topic_missing"
        assert "机密客户" not in dec_bare.question
    finally:
        cold.close()


def test_session_memory_revoke_cancels_active_slow_brain_host():
    async def _run():
        class _DummyWS:
            async def send(self, _raw: str) -> None:
                return None

        session = Session(Config(stt="none", provider="fake:scripted", decider="local"), _DummyWS())
        session.ensure_agent_os()
        assert session.slow_brain_host is not None
        host: SlowBrainHost = session.slow_brain_host

        bridge_revoked = False

        class _FakeBridge:
            def revoke(self) -> None:
                nonlocal bridge_revoked
                bridge_revoked = True

        host.engine.active_desktop_bridge = _FakeBridge()
        interrupt_mock = AsyncMock()
        host.engine.interrupt_task = interrupt_mock  # type: ignore[method-assign]

        cancelled = asyncio.Event()

        async def _stuck_task():
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        bg = asyncio.create_task(_stuck_task())
        await asyncio.sleep(0)
        task_rec = TaskRecord(task_id="t_live_1", matter_id=None, goal="制作汇报PPT", status="running")
        host._active_run = ActiveSlowBrainRun(
            task=task_rec,
            raw_utterance="制作汇报PPT",
            workdir=Path("."),
            status="running",
            asyncio_task=bg,
        )
        assert host.is_running is True

        # Disabling or purging memory on Session must synchronously revoke SlowBrainHost!
        session.set_memory("", enabled=False, clear=True)
        await asyncio.sleep(0)

        assert bridge_revoked is True
        assert host.is_running is False
        assert host.active_run is None
        assert cancelled.is_set() is True
        interrupt_mock.assert_awaited_once_with(task_rec)

    asyncio.run(_run())
