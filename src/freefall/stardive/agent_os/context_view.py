"""Strictly scoped, KV-cache-friendly context view builders for Fast Brain, Longform, and Slow Brain."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from freefall.stardive.agent_os.conversation import ConversationCoordinator
from freefall.stardive.agent_os.memory_scope import summary_excerpt
from freefall.stardive.agent_os.models import ArtifactRecord, MatterRecord, MemoryRule, TaskRecord


@dataclass(frozen=True)
class _RecentHistory:
    seq: int = 0
    summary: str = ""
    covered_seq: int = 0
    facts: tuple[str, ...] = ()
    exchanges: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class FastBrainContextView:
    """Append-only incremental tail context for Fast Brain without mutating frozen system prefix."""

    matter_id: str | None
    state_seq: int
    privacy_epoch: int
    effective_rules: tuple[MemoryRule, ...]
    immediate_facts: tuple[str, ...]
    task_deltas: tuple[dict[str, Any], ...]
    recent_exchanges: tuple[dict[str, Any], ...]
    focus_artifact: ArtifactRecord | None
    prompt_tail_block: str


@dataclass(frozen=True)
class LongformContextView:
    """Strictly scoped view for pure-text / summary generation (screen & auto-insert off by default)."""

    matter_id: str | None
    privacy_epoch: int
    allow_screen: bool
    allow_auto_insert: bool
    effective_rules: tuple[MemoryRule, ...]
    immediate_facts: tuple[str, ...]
    referenced_artifact: ArtifactRecord | None
    recent_exchanges: tuple[dict[str, Any], ...]
    context_block: str


@dataclass(frozen=True)
class SlowBrainContextView:
    """Isolated task brief for Codex / external engines (never leaks global INDEX or other matters)."""

    matter_id: str | None
    task_id: str
    privacy_epoch: int
    effective_rules: tuple[MemoryRule, ...]
    summary_md: str
    summary_covered_seq: int
    immediate_facts: tuple[str, ...]
    artifacts: tuple[ArtifactRecord, ...]
    authorized_thread_ids: tuple[str, ...]
    brief_text: str


class ContextViewBuilder:
    """Constructs authorized per-brain views from StarDive's single runtime source of truth."""

    def __init__(
        self, coordinator: ConversationCoordinator, *, can_read_history: Callable[[], bool] | None = None
    ) -> None:
        self.coord = coordinator
        self.store = coordinator.store
        self.scope = coordinator.scope
        self._can_read_history = can_read_history or (lambda: True)

    def _recent_history(self, matter_id: str | None, epoch: int, *, exchange_limit: int = 0) -> _RecentHistory:
        """Use one event watermark for both reads. Never serve an old summary without its corrections."""
        if not self._can_read_history():
            return _RecentHistory()
        try:
            seq = self.store.latest_seq(matter_id=matter_id)
            matter = self.store.get_matter(matter_id) if matter_id else None
            if matter_id and (matter is None or matter.status != "active" or matter.summary_covered_seq > seq):
                return _RecentHistory()
            facts = self._immediate_facts_for_matter(matter, seq) if matter else ()
            exchanges = self._recent_exchanges(matter_id, seq, exchange_limit) if exchange_limit else ()
            if not self._can_read_history() or self.store.privacy_epoch() != epoch:
                return _RecentHistory()
            return _RecentHistory(
                seq, matter.summary_md if matter else "", matter.summary_covered_seq if matter else 0, facts, exchanges
            )
        except (sqlite3.Error, OSError, ValueError):
            return _RecentHistory()

    def _immediate_facts_for_matter(self, matter: MatterRecord, through_seq: int) -> tuple[str, ...]:
        events = self.store.list_recent_events(
            matter_id=matter.matter_id,
            after_seq=matter.summary_covered_seq,
            through_seq=through_seq,
            kinds=("fact_update", "verified_edit_diff", "action_evidence", "artifact_registered"),
            limit=60,
        )
        facts: list[str] = []
        for ev in events:
            p = ev.payload
            if ev.kind == "fact_update" and p.get("fact"):
                facts.append(f"[最新事实 seq={ev.seq}] {p['fact']}")
            elif ev.kind == "verified_edit_diff" and p.get("summary"):
                facts.append(f"[已验证改动 {p.get('before_ref', '')}→{p.get('after_ref', '')}] {p['summary']}")
            elif ev.kind == "artifact_registered" and p.get("ref"):
                facts.append(f"[产出物 {p['ref']}] {p.get('title', '')} ({p.get('artifact_type', '')}, {p.get('verification_status', '')})")
            elif ev.kind == "action_evidence" and p.get("action_summary"):
                # Preserve exact 6-state evidence; never claim dispatched/unknown is completed.
                facts.append(f"[动作证据] {p['action_summary']} -> {p.get('evidence_label', p.get('evidence_state', ''))}")
        return tuple(facts)

    def _recent_exchanges(self, matter_id: str | None, through_seq: int, limit: int) -> tuple[dict[str, Any], ...]:
        events = self.store.list_recent_events(
            conversation_id=self.coord.conversation_id,
            matter_id=matter_id,
            through_seq=through_seq,
            kinds=("user_input", "assistant_reply"),
            limit=limit,
        )
        out: list[dict[str, Any]] = []
        for e in events:
            if e.kind == "user_input":
                out.append({"seq": e.seq, "role": "user", "text": str(e.payload.get("raw_text", ""))[:600]})
            elif e.kind == "assistant_reply":
                out.append(
                    {
                        "seq": e.seq,
                        "role": "assistant",
                        "source": e.source,
                        "text": str(e.payload.get("text", ""))[:900],
                        "artifact_ref": str(e.payload.get("artifact_ref", "")),
                    }
                )
        return tuple(out)

    def build_fast_brain_view(
        self,
        *,
        query_text: str,
        matter_id: str | None = None,
        since_state_seq: int = 0,
    ) -> FastBrainContextView:
        eff_matter = matter_id if matter_id is not None else self.coord.current_matter_id
        epoch = self.store.privacy_epoch()
        rules = tuple(
            self.scope.resolve_effective_rules(
                matter_id=eff_matter,
                query_text=query_text,
                include_global=True,
            )
        )
        history = self._recent_history(eff_matter, epoch, exchange_limit=8)
        summary_md, facts, latest_seq = history.summary, history.facts, history.seq

        tasks = self.store.list_tasks(matter_id=eff_matter, limit=8) if eff_matter else []
        task_deltas = tuple(
            {
                "task_id": t.task_id,
                "status": t.status,
                "evidence_state": t.evidence_state.value,
                "milestone": t.milestone,
                "needs_input": t.needs_input,
                "question": t.question,
                "revision": t.revision,
            }
            for t in tasks
            if t.updated_at >= 0
        )
        focus_art = (
            self.store.get_artifact_by_ref(self.coord.focus_artifact_ref)
            if self.coord.focus_artifact_ref
            else None
        )
        if focus_art is not None and focus_art.matter_id != eff_matter:
            focus_art = None
        blocks: list[str] = [f"[AGENT_OS_STATE seq={latest_seq} matter={eff_matter or 'unbound'} epoch={epoch}]"]
        if rules:
            blocks.append(
                "当前生效规则：\n"
                + "\n".join(
                    f"- [{r.scope_kind.value}:{r.rule_key}] {r.value}"
                    + (f"（条件：{r.condition}）" if r.condition else "")
                    for r in rules
                )
            )
        if summary_md:
            blocks.append("事项摘要：\n" + summary_excerpt(summary_md, 800))
        if facts:
            blocks.append("实时事实与动作证据（以最新 seq 为准）：\n" + "\n".join(facts[-10:]))
        if task_deltas and latest_seq >= since_state_seq:
            blocks.append(
                "活跃任务状态：\n"
                + "\n".join(
                    f"- {d['task_id']} [{d['status']}/{d['evidence_state']}] {d['milestone']}"
                    + (f" | 待确认：{d['question']}" if d["needs_input"] and d["question"] else "")
                    for d in task_deltas
                )
            )
        if focus_art is not None:
            blocks.append(f"当前焦点产出物：{focus_art.ref} ({focus_art.artifact_type}) {focus_art.title}")

        return FastBrainContextView(
            matter_id=eff_matter,
            state_seq=latest_seq,
            privacy_epoch=epoch,
            effective_rules=rules,
            immediate_facts=facts,
            task_deltas=task_deltas,
            recent_exchanges=history.exchanges,
            focus_artifact=focus_art,
            prompt_tail_block="\n".join(blocks),
        )

    def build_longform_view(
        self,
        *,
        query_text: str,
        matter_id: str | None = None,
        artifact_ref: str | None = None,
        allow_screen: bool = False,
        allow_auto_insert: bool = False,
    ) -> LongformContextView:
        """Pure-text view: screen attachment and desktop auto-insert are strictly opt-in (default False)."""
        eff_matter = matter_id if matter_id is not None else self.coord.current_matter_id
        epoch = self.store.privacy_epoch()
        rules = tuple(
            self.scope.resolve_effective_rules(
                matter_id=eff_matter,
                query_text=query_text,
                include_global=True,
            )
        )
        history = self._recent_history(eff_matter, epoch, exchange_limit=10)
        summary_md, facts = history.summary, history.facts
        art: ArtifactRecord | None = None
        if artifact_ref:
            candidate = self.store.get_artifact_by_ref(artifact_ref)
            if candidate is not None and candidate.matter_id == eff_matter:
                art = candidate
        elif eff_matter:
            res = self.coord.resolve_artifact_reference(query_text, matter_id=eff_matter)
            art = res.resolved

        parts: list[str] = []
        if rules:
            parts.append(
                "当前生效规则：\n"
                + "\n".join(f"- [{r.rule_key}] {r.value}" for r in rules)
            )
        if summary_md:
            parts.append("事项背景：\n" + summary_excerpt(summary_md, 1200))
        if facts:
            parts.append("最新事实与证据：\n" + "\n".join(facts[-12:]))
        if art is not None:
            parts.append(
                f"当前引用产出物：{art.ref}（{art.title}，类型 {art.artifact_type}，状态 {art.verification_status}）\n"
                f"产出物摘要/正文：\n{art.summary or '（未提供摘要）'}"
            )
        return LongformContextView(
            matter_id=eff_matter,
            privacy_epoch=epoch,
            allow_screen=allow_screen,
            allow_auto_insert=allow_auto_insert,
            effective_rules=rules,
            immediate_facts=facts,
            referenced_artifact=art,
            recent_exchanges=history.exchanges,
            context_block="\n\n".join(parts),
        )

    def build_slow_brain_view(
        self,
        *,
        task: TaskRecord,
        raw_utterance: str,
        intent_hint: str,
        target_artifact_ref: str | None = None,
    ) -> SlowBrainContextView:
        """Strictly isolated task view for Codex: only current matter rules, facts, and authorized threads."""
        eff_matter = task.matter_id
        epoch = self.store.privacy_epoch()
        rules = tuple(
            self.scope.resolve_effective_rules(
                matter_id=eff_matter,
                task_id=task.task_id,
                query_text=f"{raw_utterance} {intent_hint}",
                include_global=True,
            )
        )
        history = self._recent_history(eff_matter, epoch)
        summary_md, covered_seq, facts = history.summary, history.covered_seq, history.facts
        artifacts = tuple(self.store.list_artifacts(matter_id=eff_matter, latest_only=True, limit=10)) if eff_matter else ()
        runs = self.store.list_authorized_engine_runs(matter_id=eff_matter) if eff_matter else []
        thread_ids = tuple(dict.fromkeys(r.thread_id for r in runs if r.thread_id))

        target_art = self.store.get_artifact_by_ref(target_artifact_ref) if target_artifact_ref else None
        if target_art is not None and target_art.matter_id != eff_matter:
            target_art = None

        sections = [
            f"任务 ID：{task.task_id}（run_id={task.run_id}，target={task.target_id}）",
            f"用户完整原话：{raw_utterance}",
            f"改写后目标：{intent_hint or task.goal}",
        ]
        if target_art is not None:
            sections.append(
                f"指定目标产出物：{target_art.ref} | {target_art.title} | 路径：{target_art.location or '无'} | "
                f"内容摘要：{target_art.summary[:600]}"
            )
        if rules:
            sections.append(
                "必须遵守的当前生效规则（仅限本事项与全局偏好）：\n"
                + "\n".join(
                    f"- [{r.rule_key}] {r.value}" + (f"（适用条件：{r.condition}）" if r.condition else "")
                    for r in rules
                )
            )
        if summary_md:
            sections.append(f"事项历史摘要（截至 seq={covered_seq}）：\n{summary_md}")
        if facts:
            sections.append("摘要之后的最新实时事实（优先级高于旧摘要）：\n" + "\n".join(facts))
        if artifacts:
            sections.append(
                "本事项可用产出物版本：\n"
                + "\n".join(f"- {a.ref}: {a.title} ({a.artifact_type}, {a.verification_status})" for a in artifacts)
            )
        return SlowBrainContextView(
            matter_id=eff_matter,
            task_id=task.task_id,
            privacy_epoch=epoch,
            effective_rules=rules,
            summary_md=summary_md,
            summary_covered_seq=covered_seq,
            immediate_facts=facts,
            artifacts=artifacts,
            authorized_thread_ids=thread_ids,
            brief_text="\n\n".join(sections),
        )
