"""Offline tests for silent Human-Agent revision delta memory, Phase-2 local manual-edit diffs,
anti-overfit cross-matter skill playbook promotion, conflict-only preflight, and privacy isolation."""

from __future__ import annotations

import asyncio
import zipfile
from pathlib import Path

from freefall.stardive.agent_os.context_view import ContextViewBuilder
from freefall.stardive.agent_os.conversation import ConversationCoordinator
from freefall.stardive.agent_os.memory_scope import (
    AgentOSConsolidationScheduler,
    DeepSeekMemoryConsolidator,
    MemoryScopeManager,
)
from freefall.stardive.agent_os.models import EvidenceState, TaskRecord
from freefall.stardive.agent_os.revision_delta import (
    RevisionDeltaEngine,
    diff_document_skeletons,
    extract_document_skeleton,
)
from freefall.stardive.agent_os.store import AgentOSStore
from freefall.stardive.context import ColdMemoryStore
from freefall.stardive.engines.native.preflight import PreFlightAlignment, resolve_preflight_reply
from freefall.stardive.engines.native.protocol import ToolContext
from freefall.stardive.engines.native.skills import SkillManager
from freefall.stardive.engines.native.tools import build_default_tool_registry
from freefall.stardive.engines.base import ObservedDesktopToolGate
from freefall.providers.tool_stream import ToolCall

_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def _make_pptx(path: Path, slides: list[tuple[str, list[str]]], *, with_charts: int = 0) -> Path:
    entries: dict[str, bytes] = {}
    ct_parts = [
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
    ]
    pres_rels = []
    sld_ids = []
    for idx, (title, bullets) in enumerate(slides, start=1):
        rid = f"rId{idx}"
        ct_parts.append(
            f'<Override PartName="/ppt/slides/slide{idx}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        )
        pres_rels.append(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{idx}.xml"/>'
        )
        sld_ids.append(f'<p:sldId id="{255 + idx}" r:id="{rid}"/>')
        paras = [f"<a:p><a:r><a:t>{title}</a:t></a:r></a:p>"] + [
            f"<a:p><a:r><a:t>{b}</a:t></a:r></a:p>" for b in bullets
        ]
        charts_xml = "".join("<c:chart/>" for _ in range(with_charts if idx == 1 else 0))
        slide_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
            "<p:cSld><p:spTree><p:sp><p:txBody>"
            + "".join(paras)
            + "</p:txBody></p:sp>"
            + charts_xml
            + "</p:spTree></p:cSld></p:sld>"
        )
        entries[f"ppt/slides/slide{idx}.xml"] = slide_xml.encode("utf-8")

    entries["[Content_Types].xml"] = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        + "".join(ct_parts)
        + "</Types>"
    ).encode("utf-8")
    entries["_rels/.rels"] = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<Relationships xmlns="{_REL_NS}">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>'
        "</Relationships>"
    ).encode("utf-8")
    entries["ppt/presentation.xml"] = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:r="{_REL_NS}">'
        "<p:sldIdLst>" + "".join(sld_ids) + "</p:sldIdLst></p:presentation>"
    ).encode("utf-8")
    entries["ppt/_rels/presentation.xml.rels"] = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<Relationships xmlns="{_REL_NS}">' + "".join(pres_rels) + "</Relationships>"
    ).encode("utf-8")

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return path


def _make_docx(path: Path, paragraphs: list[tuple[bool, str]]) -> Path:
    body = []
    for is_heading, text in paragraphs:
        ppr = '<w:pPr><w:pStyle w:val="Heading1"/></w:pPr>' if is_heading else ""
        body.append(f"<w:p>{ppr}<w:r><w:t>{text}</w:t></w:r></w:p>")
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>" + "".join(body) + "</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            "</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{_REL_NS}">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            "</Relationships>",
        )
        zf.writestr("word/document.xml", doc_xml)
    return path


def _make_env(tmp_path: Path):
    cold = ColdMemoryStore(":memory:")
    store = AgentOSStore(cold, markdown_dir=tmp_path / "agent-os")
    coord = ConversationCoordinator(store)
    views = ContextViewBuilder(coord)
    return store, coord.scope, coord, views


def _tool_ctx(
    coord: ConversationCoordinator,
    *,
    task: TaskRecord,
    workdir: Path,
    allow_history: bool = True,
    steer_notes: list[str] | None = None,
    loaded_skills: set[str] | None = None,
) -> ToolContext:
    return ToolContext(
        task=task,
        run_id="run-1",
        workdir=workdir,
        privacy_epoch=coord.store.privacy_epoch(),
        coordinator=coord,
        tool_gate=ObservedDesktopToolGate(coord),
        allow_desktop=False,
        allow_history=allow_history,
        skill_manager=SkillManager(),
        steer_notes=list(steer_notes or []),
        loaded_skills=set(loaded_skills or set()),
    )


def test_phase2_local_manual_edit_diff_and_dedupe_for_pptx(tmp_path: Path) -> None:
    """User opens StarDive-created PPTX in PowerPoint, cuts verbose text & moves conclusion first, saves.
    Background scan silently detects the sha256 change, extracts structural diff, records a delta card
    and revision_notes.md, and deduplicates subsequent scans."""
    store, scope, coord, views = _make_env(tmp_path)
    matter = store.upsert_matter(matter_id="M-client-a", title="客户A季度汇报")
    workdir = tmp_path / "ws"
    workdir.mkdir()
    deck_path = workdir / "Q1汇报.pptx"

    # Agent v1: verbose prose per slide, conclusion buried at the end
    verbose_body = "这里是一段非常冗长的背景铺垫与过程描述，把所有细枝末节都堆在一页幻灯片里导致观众一眼看不清重点，而且缺少清晰的要点结构。" * 2
    _make_pptx(
        deck_path,
        [
            ("项目背景介绍", [verbose_body]),
            ("市场环境分析", [verbose_body]),
            ("核心结论与关键数据", [verbose_body]),
        ],
    )

    task = TaskRecord(
        task_id="T-ppt-1",
        matter_id=matter.matter_id,
        goal="做一份客户A季度汇报PPT",
        status="running",
        evidence_state=EvidenceState.DISPATCHED,
    )
    reg = build_default_tool_registry()
    ctx = _tool_ctx(coord, task=task, workdir=workdir, loaded_skills={"ppt-deck"})
    out = asyncio.run(
        reg.execute(
            ToolCall("c1", "artifact_register", arguments={"path": "Q1汇报.pptx", "title": "Q1汇报"}),
            ctx,
        )
    )
    assert out.ok and out.registered_artifact is not None
    snap = store.get_artifact_snapshot(out.registered_artifact.artifact_id, version=1)
    assert snap is not None and snap.skill_id == "ppt-deck"
    assert snap.metrics["units"] == 3 and snap.metrics["avg_chars_per_unit"] >= 100

    # User manually edits the local PPTX file: moves conclusion first, cuts copy to crisp bullets, adds charts
    _make_pptx(
        deck_path,
        [
            ("核心结论与关键数据", ["- 营收增长 38%", "- 留存提升 12%", "- Q2 聚焦大客户"]),
            ("执行计划", ["- 4月上线路由", "- 5月扩充技能", "- 6月全量发布"]),
        ],
        with_charts=2,
    )

    # Background 5-minute consolidation scheduler silently scans registered artifacts
    consolidator = DeepSeekMemoryConsolidator(store, summarize_fn=lambda t, s, e: "背景摘要")
    scheduler = AgentOSConsolidationScheduler(consolidator)
    updated_count = asyncio.run(scheduler.run_once(force=True))
    assert updated_count >= 1

    deltas = store.list_revision_deltas(matter_id=matter.matter_id)
    assert len(deltas) == 1
    d = deltas[0]
    assert d.source_kind == "local_manual_edit"
    assert d.skill_id == "ppt-deck"
    assert "篇幅大幅精简" in d.delta_summary_md
    assert "前置" in d.delta_summary_md

    # Dedupe: a second scan with no further manual edit must NOT create a duplicate delta
    assert RevisionDeltaEngine(store).scan_recent_manual_edits() == []
    assert len(store.list_revision_deltas(matter_id=matter.matter_id)) == 1

    # Matter-scoped revision_notes.md exported and injected into SlowBrainBrief ONLY for this matter
    mdir = store.matter_markdown_dir(matter)
    assert mdir is not None and (mdir / "revision_notes.md").is_file()
    brief_a = views.build_slow_brain_view(task=task, raw_utterance="继续完善Q1汇报", intent_hint="继续完善Q1汇报")
    assert "本事项历史改稿复盘" in brief_a.brief_text
    assert "篇幅大幅精简" in brief_a.brief_text

    # Cross-matter strict isolation: Customer B must NEVER see Customer A's private revision card
    matter_b = store.upsert_matter(matter_id="M-client-b", title="客户B方案")
    task_b = TaskRecord(
        task_id="T-ppt-b",
        matter_id=matter_b.matter_id,
        goal="做一份客户B方案PPT",
        status="running",
        evidence_state=EvidenceState.DISPATCHED,
    )
    brief_b = views.build_slow_brain_view(task=task_b, raw_utterance="做一份客户B方案PPT", intent_hint="做一份客户B方案PPT")
    assert "本事项历史改稿复盘" not in brief_b.brief_text
    assert "客户A" not in brief_b.brief_text


def test_silent_anti_overfit_promotion_and_on_demand_skill_load_attachment(tmp_path: Path) -> None:
    """Single-task revision stays matter-scoped in candidates (not promoted globally).
    A second independent task with the same abstract style silently promotes into the skill playbook
    and attaches on demand during `skill_load("ppt-deck")` with zero client private data leaked."""
    store, _, coord, _ = _make_env(tmp_path)
    reg = build_default_tool_registry()
    m1 = store.upsert_matter(matter_id="M-1", title="绝密客户Alpha")
    m2 = store.upsert_matter(matter_id="M-2", title="绝密客户Beta")

    for idx, (m, secret_proj) in enumerate(((m1, "Alpha888万报价"), (m2, "Beta999万报价")), start=1):
        ws = tmp_path / f"ws-{idx}"
        ws.mkdir()
        p = ws / f"deck{idx}.pptx"
        _make_pptx(p, [(f"{secret_proj}背景", ["非常冗长的大段正文说明，内容很多没有重点。" * 6])])
        task = TaskRecord(
            task_id=f"T-{idx}",
            matter_id=m.matter_id,
            goal=f"做{secret_proj}PPT",
            status="running",
            evidence_state=EvidenceState.DISPATCHED,
        )
        ctx_v1 = _tool_ctx(coord, task=task, workdir=ws, loaded_skills={"ppt-deck"})
        r1 = asyncio.run(reg.execute(ToolCall("c1", "artifact_register", arguments={"path": p.name, "title": f"稿{idx}"}), ctx_v1))
        assert r1.ok and r1.registered_artifact is not None

        # Phase 1 dialogue revision: user steers to trim & keep concise minimal style
        _make_pptx(p, [("核心结论", ["- 要点一", "- 要点二", "- 要点三"])])
        ctx_v2 = _tool_ctx(
            coord,
            task=task,
            workdir=ws,
            loaded_skills={"ppt-deck"},
            steer_notes=["太啰嗦了，删掉一半改成三条要点，保持极简商务风别用大红"],
        )
        r2 = asyncio.run(
            reg.execute(
                ToolCall(
                    "c2",
                    "artifact_register",
                    arguments={"path": p.name, "title": f"稿{idx}", "artifact_id": r1.registered_artifact.artifact_id},
                ),
                ctx_v2,
            )
        )
        assert r2.ok

        # Check skill_load output after task 1 vs task 2
        load_out = asyncio.run(reg.execute(ToolCall("sk", "skill_load", arguments={"skill_id": "ppt-deck"}), ctx_v2))
        assert load_out.ok
        if idx == 1:
            # Anti-overfit: 1 single task must NOT promote to global skill playbook yet!
            assert "个人历史优化套路" not in load_out.output
        else:
            # 2 distinct tasks confirmed -> silently promoted and attached on demand!
            assert "个人历史优化套路" in load_out.output
            assert "控制篇幅精简" in load_out.output
            assert "极简商务" in load_out.output
            # Strict privacy: zero private client names/numbers in cross-matter skill playbook!
            assert "Alpha888" not in load_out.output
            assert "Beta999" not in load_out.output


def test_conflict_only_preflight_nudge_and_spoken_resolution(tmp_path: Path) -> None:
    """No conflict -> 100% silent PROCEED. Opposite-polarity revision against an established habit ->
    Step-0 PreFlight surfaces a compact 2-option choice; spoken reply resolves and clears the conflict."""
    store, _, coord, _ = _make_env(tmp_path)
    engine = RevisionDeltaEngine(store)
    pf = PreFlightAlignment()

    # Establish concise habit silently across 2 tasks
    engine._update_playbook_signals(
        skill_id="ppt-deck",
        signals=[("brevity", "concise", "控制篇幅精简，每页/每段聚焦核心短句与 3 条以内要点，避免大段堆字")],
        task_id="T-a",
        matter_id="M-a",
    )
    engine._update_playbook_signals(
        skill_id="ppt-deck",
        signals=[("brevity", "concise", "控制篇幅精简，每页/每段聚焦核心短句与 3 条以内要点，避免大段堆字")],
        task_id="T-b",
        matter_id="M-b",
    )

    # Without conflict: explicit topic proceeds silently (zero user disturbance!)
    d_silent = pf.evaluate("帮我做一份新能源汽车2027趋势分析PPT", coordinator=coord, allow_history=True)
    assert d_silent.action == "proceed"

    # Now latest revision flips to detailed -> genuine orthogonal conflict recorded
    engine._update_playbook_signals(
        skill_id="ppt-deck",
        signals=[("brevity", "detailed", "保留充分背景与完整细节展开，不要过度删减正文说明")],
        task_id="T-c",
        matter_id="M-c",
    )
    pb = store.get_skill_playbook("ppt-deck")
    assert pb is not None and pb.conflict is not None and "精简要点风" in pb.conflict_note

    # Next matching PPT request gets a compact 2-option conflict confirmation
    d_conflict = pf.evaluate("帮我做一份新能源汽车2027趋势分析PPT", coordinator=coord, allow_history=True)
    assert d_conflict.action == "confirm_scope"
    assert d_conflict.reason == "playbook_style_conflict"
    assert len(d_conflict.options) == 2
    assert d_conflict.options[0].mode == "use_playbook_default"
    assert d_conflict.options[1].mode == "use_recent_override"

    # Natural spoken Chinese ordinal reply matches Option 1 cleanly
    picked, _ = resolve_preflight_reply("选第一个吧", d_conflict)
    assert picked is not None and picked.mode == "use_playbook_default"
    assert store.clear_skill_playbook_conflict("ppt-deck") is True

    # Once cleared, next PPT request is 100% silent again
    d_after = pf.evaluate("帮我做一份新能源汽车2027趋势分析PPT", coordinator=coord, allow_history=True)
    assert d_after.action == "proceed"

    # If user explicitly states style in prompt ("写详细一点"), never nag even when conflict exists
    engine._update_playbook_signals(
        skill_id="ppt-deck",
        signals=[("brevity", "detailed", "保留充分背景与完整细节展开，不要过度删减正文说明")],
        task_id="T-d",
        matter_id="M-d",
    )
    d_explicit = pf.evaluate("帮我做一份新能源汽车2027趋势分析PPT，写详细一点", coordinator=coord, allow_history=True)
    assert d_explicit.action == "proceed"


def test_privacy_isolation_secret_rejection_and_atomic_purge(tmp_path: Path) -> None:
    """Temp session (`allow_history=False`), secret-bearing files, forget_matter, and purge_all
    must strictly block leakage, reject secrets, and atomically wipe snapshots/deltas/playbooks."""
    store, _, coord, views = _make_env(tmp_path)
    reg = build_default_tool_registry()
    ws = tmp_path / "ws"
    ws.mkdir()

    # 1. Secret-bearing document must never be snapshotted
    secret_doc = ws / "leak.docx"
    _make_docx(secret_doc, [(True, "配置文档"), (False, "生产 API Key: sk-1234567890abcdef1234567890abcdef")])
    assert extract_document_skeleton(secret_doc) is None

    # 2. Seed valid playbook + matter delta first
    m = store.upsert_matter(matter_id="M-p", title="隐私测试事项")
    doc = ws / "report.docx"
    _make_docx(doc, [(True, "背景"), (False, "超长正文描述。" * 40)])
    task = TaskRecord(
        task_id="T-p1",
        matter_id=m.matter_id,
        goal="写方案文档",
        status="running",
        evidence_state=EvidenceState.DISPATCHED,
    )
    ctx_on = _tool_ctx(coord, task=task, workdir=ws, allow_history=True, loaded_skills={"ppt-deck"})
    asyncio.run(reg.execute(ToolCall("c1", "artifact_register", arguments={"path": doc.name, "title": "方案"}), ctx_on))
    # Promote a playbook pattern
    rev_eng = RevisionDeltaEngine(store)
    for tid in ("T-1", "T-2"):
        rev_eng._update_playbook_signals(
            skill_id="ppt-deck",
            signals=[("brevity", "concise", "控制篇幅精简，每页/每段聚焦核心短句与 3 条以内要点，避免大段堆字")],
            task_id=tid,
            matter_id=m.matter_id,
        )
    # Manually edit docx
    _make_docx(doc, [(True, "核心结论"), (False, "- 要点一"), (False, "- 要点二"), (False, "- 要点三")])
    assert rev_eng.scan_recent_manual_edits()

    # 3. Session-only (`allow_history=False`): must NOT read playbook, deltas, or profile, and must NOT write snapshots
    ctx_off = _tool_ctx(coord, task=task, workdir=ws, allow_history=False)
    sk_off = asyncio.run(reg.execute(ToolCall("s1", "skill_load", arguments={"skill_id": "ppt-deck"}), ctx_off))
    assert sk_off.ok and "个人历史优化套路" not in sk_off.output

    brief_off = views.build_slow_brain_view(
        task=task,
        raw_utterance="继续写方案",
        intent_hint="继续写方案",
        allow_history=False,
    )
    assert "本事项历史改稿复盘" not in brief_off.brief_text

    doc2 = ws / "ephemeral.md"
    doc2.write_text("# 临时草稿\n\n内容。\n", encoding="utf-8")
    r_off = asyncio.run(reg.execute(ToolCall("c2", "artifact_register", arguments={"path": doc2.name, "title": "临时"}), ctx_off))
    assert r_off.ok and r_off.registered_artifact is not None
    assert store.get_artifact_snapshot(r_off.registered_artifact.artifact_id) is None

    # 4. Stale privacy_epoch write rejected; purge_all atomically clears all 3 tables & disk exports
    old_epoch = store.privacy_epoch()
    store.purge_all()
    assert store.list_recent_artifact_snapshots() == []
    assert store.list_revision_deltas() == []
    assert store.list_skill_playbooks() == []
    assert not (tmp_path / "agent-os" / "matters").exists()
    assert (
        rev_eng._update_playbook_signals(
            skill_id="ppt-deck",
            signals=[("brevity", "concise", "精简")],
            task_id="T-stale",
            matter_id="M-stale",
            expected_privacy_epoch=old_epoch,
        )
        is None
    )
    assert store.list_skill_playbooks() == []


def test_markdown_manual_edit_skeleton_diff(tmp_path: Path) -> None:
    """Markdown / text deliverables also support accurate local manual-edit diffs."""
    f1 = tmp_path / "draft.md"
    f1.write_text(
        "# 项目背景\n\n" + ("这是一段很长很长的背景介绍文字，没有条理也没有重点。" * 10) + "\n\n# 总结\n\n最后一点总结。\n",
        encoding="utf-8",
    )
    s1 = extract_document_skeleton(f1)
    assert s1 is not None

    f2 = tmp_path / "final.md"
    f2.write_text(
        "# 核心结论\n\n- 增长 40%\n- 成本下降 25%\n- 交付提速 2 倍\n\n# 下一步\n\n- 完成联调\n",
        encoding="utf-8",
    )
    s2 = extract_document_skeleton(f2)
    assert s2 is not None

    diff = diff_document_skeletons(s1, s2)
    assert diff.has_changes
    dims = {(d, p) for d, p, _ in diff.style_signals}
    assert ("brevity", "concise") in dims
    assert ("format", "bulletized") in dims
    assert ("structure", "conclusion_first") in dims


def test_native_engine_steer_auto_harvest_and_forget_matter_pruning(tmp_path: Path) -> None:
    """End-to-end NativeSlowBrainEngine run: mid-run hot steer + auto-harvested deliverable records
    a Phase 1 revision delta, `matter_memory_read` respects `allow_history`, and `forget_matter`
    wipes snapshots/deltas and prunes matter-sourced playbook candidates."""
    from freefall.config import Config
    from freefall.providers.tool_stream import TextDelta, ToolCallReady, TurnDone
    from freefall.stardive.engines.native.engine import NativeSlowBrainEngine

    store, _, coord, views = _make_env(tmp_path)
    matter = store.upsert_matter(matter_id="M-e2e", title="端到端项目")
    ws = tmp_path / "ws-e2e"
    ws.mkdir()

    task = TaskRecord(
        task_id="T-e2e-1",
        matter_id=matter.matter_id,
        goal="写一份项目汇报文档",
        status="running",
        evidence_state=EvidenceState.DISPATCHED,
    )
    view = views.build_slow_brain_view(task=task, raw_utterance=task.goal, intent_hint=task.goal)

    class _FakeClient:
        model_name = "fake-slow-brain"
        supports_tools = True
        supports_images = False

        def __init__(self, engine_ref: list[NativeSlowBrainEngine]) -> None:
            self.step = 0
            self.engine_ref = engine_ref

        async def stream_turn(self, messages, *, tools=(), **kwargs):
            self.step += 1
            if self.step == 1:
                yield ToolCallReady(
                    ToolCall(
                        "tc1",
                        "workspace_write",
                        arguments={
                            "path": "项目汇报.md",
                            "content": "# 项目背景\n\n" + ("非常冗长的背景铺垫内容。" * 15) + "\n",
                        },
                    )
                )
                yield TurnDone("tool_calls")
                # Enqueue a mid-run hot steer right after step 1 writes v1
                await self.engine_ref[0].steer_task(task, "太啰嗦了，删掉一半改成三条要点")
                return
            if self.step == 2:
                yield ToolCallReady(
                    ToolCall(
                        "tc2",
                        "workspace_write",
                        arguments={
                            "path": "项目汇报.md",
                            "content": "# 核心结论\n\n- 增长 40%\n- 成本降 20%\n- 按期交付\n",
                        },
                    )
                )
                yield TurnDone("tool_calls")
                return
            yield TextDelta("已完成项目汇报文档，已按您的意见精简为三条核心要点。")
            yield TurnDone("stop")

    holder: list[NativeSlowBrainEngine] = []
    client = _FakeClient(holder)
    engine = NativeSlowBrainEngine(
        coord,
        config=Config(),
        tool_gate=ObservedDesktopToolGate(coord),
        model_client=client,
    )
    holder.append(engine)

    res = asyncio.run(engine.start_task(task, view, workdir=ws, allow_history=True))
    assert res.status == "completed"
    assert len(res.artifacts) == 1

    deltas = store.list_revision_deltas(matter_id=matter.matter_id)
    assert len(deltas) == 1
    assert deltas[0].source_kind == "dialogue_revision"
    assert "太啰嗦了" in deltas[0].user_critiques

    # matter_memory_read exposes revisions when allow_history=True and isolates when False
    reg = build_default_tool_registry()
    out_on = asyncio.run(
        reg.execute(
            ToolCall("m1", "matter_memory_read", arguments={"section": "revisions"}),
            _tool_ctx(coord, task=task, workdir=ws, allow_history=True),
        )
    )
    assert out_on.ok and "本事项历史改稿复盘" in out_on.output
    out_off = asyncio.run(
        reg.execute(
            ToolCall("m2", "matter_memory_read", arguments={"section": "all"}),
            _tool_ctx(coord, task=task, workdir=ws, allow_history=False),
        )
    )
    assert out_off.ok and "临时会话" in out_off.output and "端到端项目" not in out_off.output

    # Verify playbook candidate recorded for this matter, and forget_matter prunes it cleanly
    pb_before = store.get_skill_playbook(deltas[0].skill_id)
    assert pb_before is not None and pb_before.candidates
    assert store.forget_matter(matter.matter_id) >= 2
    assert store.list_revision_deltas(matter_id=matter.matter_id) == []
    assert store.list_recent_artifact_snapshots(matter_id=matter.matter_id) == []
    pb_after = store.get_skill_playbook(deltas[0].skill_id)
    assert pb_after is None or all(
        matter.matter_id not in (c.get("matter_ids") or [])
        for c in pb_after.candidates
        if isinstance(c, dict)
    )
