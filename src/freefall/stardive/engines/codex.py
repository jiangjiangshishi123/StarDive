"""Codex `app-server` slow-brain adapter with StarDive-managed run mirroring and 2-step hard stop."""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
import shlex
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

from freefall.providers.chatgpt import (
    CodexClient,
    ProcessTransport,
    available_features,
    find_codex,
    login_status,
    mcp_server_names,
)
from freefall.safety.gate import SafetyGate
from freefall.stardive.agent_os.context_view import (
    CODEX_USER_FACING_INSTRUCTIONS,
    SlowBrainContextView,
)
from freefall.stardive.agent_os.conversation import ConversationCoordinator
from freefall.stardive.agent_os.models import (
    ArtifactRecord,
    EngineRunRecord,
    EvidenceState,
    TaskRecord,
)
from freefall.stardive.engines.base import (
    ApprovalCallback,
    EngineApprovalDecision,
    EngineApprovalRequest,
    EngineProbeResult,
    EngineTaskResult,
    ObservedDesktopToolGate,
    ProgressCallback,
    SlowBrainEngine,
)
from freefall.stardive.engines.delivery import delivery_result, prepare_delivery, register_delivery, snapshot_workdir

_log = logging.getLogger(__name__)

# Different sessions may share a matter directory, even through parent aliases.
# Do not let overlapping snapshots attribute a sibling run's writes to this turn.
_WORKSPACE_LOCK = threading.Lock()
_BUSY_WORKSPACES: set[Path] = set()

# Features disabled when StarDive hosts Codex so Codex thinks and StarDive owns desktop hands/memory.
_DISABLED_CODEX_FEATURES: tuple[str, ...] = (
    "computer_use",
    "browser_use",
    "browser_use_external",
    "apps",
    "hooks",
    "plugins",
    "memories",
    "goals",
    "multi_agent",
)


class CodexRpcClient(Protocol):
    """Minimal JSON-RPC client contract implemented by CodexClient and offline test doubles."""

    async def start(self) -> None: ...
    async def request(self, method: str, params: dict[str, Any], *, timeout: float = 90.0) -> dict[str, Any]: ...
    def subscribe(self, thread_id: str) -> asyncio.Queue[dict[str, Any] | None]: ...
    async def reply(self, msg: dict[str, Any], result: dict[str, Any] | None = None, *, error: dict[str, Any] | None = None) -> None: ...
    async def close(self) -> None: ...


def build_codex_slow_brain_argv(
    *,
    codex_bin: str | None = None,
    extra_args: tuple[str, ...] = (),
) -> list[str]:
    """Build hardened `codex app-server` argv overriding user config and disabling external MCP servers.

    Fails closed if MCP server enumeration cannot be verified (matching providers/chatgpt.py).
    """
    codex = codex_bin or find_codex()
    if not codex:
        raise RuntimeError("codex CLI not found")
    feats = available_features(codex)
    flags = [tok for feat in _DISABLED_CODEX_FEATURES if feat in feats for tok in ("--disable", feat)]
    mcp_names = mcp_server_names(codex, flags=flags)
    if mcp_names is None:
        raise RuntimeError("unable to verify Codex MCP server list; refusing to launch untrusted slow brain")
    argv = [
        codex,
        "app-server",
        *flags,
        "-c",
        'web_search="disabled"',
        "-c",
        "notify=[]",
        "-c",
        "sandbox_workspace_write.exclude_tmpdir_env_var=true",
        "-c",
        "sandbox_workspace_write.exclude_slash_tmp=true",
    ]
    for name in mcp_names:
        argv += ["-c", f"mcp_servers.{name}.enabled=false"]
    argv.extend(extra_args)
    return argv


_CODEX_DELIVERABLE_RE = re.compile(
    r"(?:(?:做|写|生成|制作|整理|输出|修改|重构|开发|编写).{0,24}?"
    r"(?:ppt|pptx|幻灯片|演示文稿|excel|xlsx|表格|csv|pdf|word|docx|脚本|代码|程序|网页|html|markdown|报告文件))|"
    r"(?:(?:用|交给|让)\s*codex\b)|"
    r"(?:把第\s*[0-9一二三四五六七八九十百]+\s*页.{0,12}?(?:改|调整|精简|重写|删|加))",
    re.I,
)
_CODEX_GUI_EXPORT_RE = re.compile(
    r"^(?:请)?(?:帮我)?把.{1,20}?(?:导出|另存|保存)(?:成|为)\s*(?:pdf|word|docx|excel|xlsx|csv|表格|图片|png|jpg)\b",
    re.I,
)
_CODEX_UI_ONLY_RE = re.compile(
    r"^(?:打开|关闭|退出|切换|切到|点一下|点击|双击|按一下|滚动|截图|放大|缩小|返回)\s*\S{1,16}$",
    re.I,
)
_INCOMPLETE_EXISTING_REF_RE = re.compile(
    r"(?:修改|重构|润色|精简|调整|重写|更新|导出|另存|转成|转为|重做|加一页|删一页|"
    r"第\s*[0-9一二三四五六七八九十百]+\s*页|"
    r"刚才|这个|这份|这篇|这套|那个|那份|当前|屏幕|页面|上面|里面|已有|现有|根据|基于|按照|结合|把)",
    re.I,
)
_BARE_CODEX_REQUEST_RE = re.compile(
    r"^(?:请|麻烦|可以|能不能|我想|我要|给我|帮我|帮忙|再|先|直接|快|用\s*codex\s*|交给\s*codex\s*|让\s*codex\s*)*"
    r"(?:做|写|生成|制作|新建|编写|整理|输出)"
    r"(?:一下|一?[个份篇套张页])?\s*"
    r"(?:新(?:的)?\s*)?"
    r"(?:ppt|pptx|幻灯片|演示文稿|excel|xlsx|表格|csv|pdf|word|docx|文档|脚本|代码|程序|网页|html|markdown|报告文件|方案(?:文档|文件)?)"
    r"(?:文件|文档|报告|表格)?"
    r"(?:吧|啊|呀|呢|哦|哈|好吗|行吗|可以吗)?"
    r"(?:[，,、：:；;\s]*(?:(?:主题|标题|内容|名字|要求|风格|方向|格式|页数)?是|关于|叫做|名为|比如(?:说)?|用来|然后|就是|那个))?"
    r"[。！？!?，,、：:；;….\s]*$",
    re.I,
)
_CODEX_STAGE_SUMMARIES: dict[str, str] = {
    "reasoning": "正在构思内容与结构…",
    "commandExecution": "正在制作并校验文档…",
    "fileChange": "正在写入成稿文件…",
    "agentMessage": "正在整理完成说明…",
}
_DEFAULT_PROGRESS_THROTTLE_S = 1.5
_CODEX_ERROR_REFUSAL_RE = re.compile(
    r"(?:python-pptx|ModuleNotFoundError|FileNotFoundError|PermissionError|Traceback|ImportError|"
    r"无法生成|未能生成|无法创建|未能创建|生成失败|创建失败|制作失败|缺少依赖|未安装|没有安装|"
    r"cannot\s+(?:create|generate|write|build)|failed\s+to\s+(?:create|generate|write|build)|"
    r"missing\s+dependency|not\s+installed)",
    re.I,
)


def is_codex_usable_outline(text: str) -> bool:
    """Only substantive, multi-line final content can be shown as a partial result."""
    cleaned = (text or "").strip()
    return len(cleaned) >= 80 and "\n" in cleaned and not _CODEX_ERROR_REFUSAL_RE.search(cleaned)


def is_codex_slow_brain_intent(text: str, *, has_matter_file_artifact: bool = False) -> bool:
    """Return True when a request should delegate to the Codex slow-brain deliverable engine.

    Pure desktop navigation clicks and GUI in-app exports (e.g. "帮我把订单表导出成PDF" when no
    workspace file artifact is tracked) remain on the fast brain, and pure-text Q&A remains on longform.
    """
    cleaned = (text or "").strip()
    if not cleaned or _CODEX_UI_ONLY_RE.match(cleaned):
        return False
    if not has_matter_file_artifact and _CODEX_GUI_EXPORT_RE.match(cleaned) and "codex" not in cleaned.lower():
        return False
    if _CODEX_DELIVERABLE_RE.search(cleaned):
        return True
    if has_matter_file_artifact and re.search(r"(?:改一下|修改|更新|重做|导出|加一页|删一页|润色文件)", cleaned):
        return True
    return False


def is_incomplete_codex_deliverable_request(text: str, *, has_matter_file_artifact: bool = False) -> bool:
    """Return True iff `text` hits Codex slow-brain intent but is a bare request lacking topic/object.

    Used by callers to politely ask the user for the topic and main content before starting a
    long Codex run (e.g. "做个PPT", "帮我做个PPT", "做个PPT，主题是"). Requests with a concrete
    topic (e.g. "做个PPT，主题是新年贺词") or referencing an existing document/screen return False.
    """
    cleaned = (text or "").strip()
    if not cleaned or len(cleaned) > 32:
        return False
    if not is_codex_slow_brain_intent(cleaned, has_matter_file_artifact=has_matter_file_artifact):
        return False
    if _INCOMPLETE_EXISTING_REF_RE.search(cleaned):
        return False
    return bool(_BARE_CODEX_REQUEST_RE.fullmatch(cleaned))


def _normalize_command_text(raw_command: Any, raw_params: dict[str, Any] | None = None) -> str:
    """Normalize string or argv-list command payloads so destructive shell regexes cannot be bypassed."""
    parts: list[str] = []
    for candidate in (
        raw_command,
        (raw_params or {}).get("argv"),
        (raw_params or {}).get("parsedCmd"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            parts.append(candidate.strip())
        elif isinstance(candidate, (list, tuple)):
            tokens = [str(x) for x in candidate if x is not None and str(x) != ""]
            if tokens:
                parts.append(shlex.join(tokens))
                # Also join raw space-separated form so wrapped `["sh", "-c", "rm -rf /"]` matches directly.
                parts.append(" ".join(tokens))
    return "\n".join(dict.fromkeys(parts)).strip()


def _declared_files(item: dict[str, Any]) -> list[dict[str, Any]]:
    """Keep explicit delivery claims distinct from the files touched by a tool."""
    if item.get("status") not in (None, "completed") or item.get("error") is not None:
        return [{}]
    if item.get("type") == "artifactDelivered":
        return [item]
    changes = item.get("changes", [])
    if not isinstance(changes, list):
        return [{}]
    files: list[dict[str, Any]] = []
    for change in ([item] if "path" in item else []) + changes:
        if not isinstance(change, dict):
            return [{}]
        name = change.get("path") or change.get("file") or change.get("filePath")
        kind = change.get("kind")
        kind = kind.get("type") if isinstance(kind, dict) else kind
        claim: dict[str, Any] = {"type": "fileChange", "path": name, "deleted": kind == "delete"}
        for key in ("task_id", "run_id", "matter_id", "content_hash"):
            if key in item and key in change and item[key] != change[key]:
                return [{}]
            if key in item or key in change:
                claim[key] = change.get(key, item.get(key))
        files.append(claim)
    return files or [{}]


class CodexSlowBrainEngine(SlowBrainEngine):
    """Hosts Codex `app-server` under StarDive authority.

    Guarantees:
    - Keeps Codex's own `~/.codex/sessions` untouched, never deletes it, never scans foreign threads;
    - Mirrors every StarDive-owned run's sanitized transcript into StarDive's encrypted `os_engine_runs`
      so history survives external cleanup and strictly obeys `privacy_epoch` purging;
    - Enforces two-step hard stop (`revoke tools` + `turn/interrupt` + `thread/backgroundTerminals/clean`);
    - Verifies delivered workspace files via SHA-256 and registers versioned `artifact_id@version`.
    """

    engine_kind = "codex"

    def __init__(
        self,
        coordinator: ConversationCoordinator,
        *,
        client_factory: Any | None = None,
        tool_gate: ObservedDesktopToolGate | None = None,
        safety_gate: SafetyGate | None = None,
        effort: str = "low",
        turn_timeout_s: float = 180.0,
        progress_throttle_s: float = _DEFAULT_PROGRESS_THROTTLE_S,
    ) -> None:
        self.coord = coordinator
        self.store = coordinator.store
        self._client_factory = client_factory
        self.safety_gate = safety_gate or SafetyGate(risk_profile="payment_only")
        self.tool_gate = tool_gate or ObservedDesktopToolGate(coordinator, safety_gate=self.safety_gate)
        self.effort = effort
        self.turn_timeout_s = max(1.0, float(turn_timeout_s))
        self.progress_throttle_s = max(0.0, float(progress_throttle_s))
        self._active_clients: dict[str, tuple[CodexRpcClient, str, str, str]] = {}
        # task_id -> (client, thread_id, turn_id, run_id)

    async def probe(self) -> EngineProbeResult:
        if self._client_factory is not None:
            return EngineProbeResult(
                engine_kind=self.engine_kind,
                installed=True,
                callable=True,
                detail="injected",
            )
        try:
            codex = find_codex()
        except Exception as exc:
            return EngineProbeResult(
                engine_kind=self.engine_kind,
                installed=False,
                callable=False,
                detail=str(exc),
            )
        if not codex:
            return EngineProbeResult(
                engine_kind=self.engine_kind,
                installed=False,
                callable=False,
                detail="codex_not_found",
            )
        auth = await asyncio.to_thread(login_status, codex)
        if auth == "signed-out":
            return EngineProbeResult(
                engine_kind=self.engine_kind,
                installed=True,
                callable=False,
                detail="signed-out",
            )
        try:
            _ = await asyncio.to_thread(build_codex_slow_brain_argv, codex_bin=codex)
        except Exception as exc:
            return EngineProbeResult(
                engine_kind=self.engine_kind,
                installed=True,
                callable=False,
                detail=str(exc),
            )
        return EngineProbeResult(
            engine_kind=self.engine_kind,
            installed=True,
            callable=True,
            detail=auth,
        )

    async def _open_client(self, workdir: Path) -> CodexRpcClient:
        if self._client_factory is not None:
            client = self._client_factory(workdir)
            if inspect.isawaitable(client):
                client = await client
            await client.start()
            return client
        argv = build_codex_slow_brain_argv()
        transport = ProcessTransport(argv, str(workdir))
        await transport.start()
        client = CodexClient(transport)
        await client.start()
        return client

    def _thread_params(self, workdir: Path, instructions: str) -> dict[str, Any]:
        return {
            "cwd": str(workdir),
            "sandbox": "workspace-write",
            "approvalPolicy": "on-request",
            "approvalsReviewer": "user",
            "developerInstructions": instructions,
            "serviceName": "stardive-slow-brain",
        }

    async def _default_approval(self, req: EngineApprovalRequest) -> EngineApprovalDecision:
        """Apply StarDive's `payment_only` policy by default to engine command/file approvals."""
        cmd_text = _normalize_command_text(req.command, req.raw_params) or (req.reason or "").strip()
        if req.method == "item/commandExecution/requestApproval" and cmd_text:
            from freefall.commands import Command

            v = self.safety_gate.rule_check(Command("type", {"text": cmd_text}, raw=cmd_text))
            if v is not None and v.action == "deny":
                return EngineApprovalDecision(approved=False, reason=f"denied:{v.reason}")
            pay = self.safety_gate.payment_floor(Command("type", {"text": cmd_text}, raw=cmd_text))
            if pay:
                return EngineApprovalDecision(approved=False, reason=f"payment_confirm_required:{pay}")
            return EngineApprovalDecision(approved=True, reason="payment_only_allowed", response_payload={"decision": "accept"})
        if req.method == "item/fileChange/requestApproval":
            return EngineApprovalDecision(approved=True, reason="workspace_write_allowed", response_payload={"decision": "accept"})
        return EngineApprovalDecision(approved=False, reason="unrecognized_approval_method")

    async def start_task(
        self,
        task: TaskRecord,
        view: SlowBrainContextView,
        *,
        workdir: Path,
        approval_callback: ApprovalCallback | None = None,
        progress_callback: ProgressCallback | None = None,
        is_current: Callable[[], bool] | None = None,
    ) -> EngineTaskResult:
        return await self._run_session(
            task=task,
            view=view,
            workdir=workdir,
            prompt_text=view.brief_text,
            resume_thread_id=None,
            approval_callback=approval_callback,
            progress_callback=progress_callback,
            is_current=is_current,
        )

    async def resume_task(
        self,
        task: TaskRecord,
        view: SlowBrainContextView,
        *,
        workdir: Path,
        followup_prompt: str,
        approval_callback: ApprovalCallback | None = None,
        progress_callback: ProgressCallback | None = None,
        is_current: Callable[[], bool] | None = None,
    ) -> EngineTaskResult:
        """Resume ONLY if the thread was created by StarDive, belongs to this matter, and is unrevoked."""
        candidate_tid = task.engine_thread_id
        authorized = bool(
            candidate_tid
            and self.store.is_authorized_engine_thread(
                engine_kind=self.engine_kind,
                thread_id=candidate_tid,
                matter_id=task.matter_id,
            )
        )
        prompt = f"{view.brief_text}\n\n后续要求：{followup_prompt}"
        return await self._run_session(
            task=task,
            view=view,
            workdir=workdir,
            prompt_text=prompt,
            resume_thread_id=candidate_tid if authorized else None,
            approval_callback=approval_callback,
            progress_callback=progress_callback,
            is_current=is_current,
        )

    async def _run_session(
        self,
        *,
        task: TaskRecord,
        view: SlowBrainContextView,
        workdir: Path,
        prompt_text: str,
        resume_thread_id: str | None,
        approval_callback: ApprovalCallback | None,
        progress_callback: ProgressCallback | None,
        is_current: Callable[[], bool] | None,
    ) -> EngineTaskResult:
        workdir = workdir.absolute()
        run_id = task.run_id or f"run-{uuid.uuid4().hex[:10]}"
        snapshot_epoch = view.privacy_epoch
        task = replace(task, run_id=run_id, engine_kind=self.engine_kind, privacy_epoch=snapshot_epoch)
        transcript: list[dict[str, Any]] = []
        thread_id = ""
        denied_in_turn = False
        turn_status = "unknown"
        final_text = ""
        unphased_text = ""
        command_succeeded = False
        reserved_workspace = None
        delivered_files: list[dict[str, Any]] = []
        changed: set[Path] = set()
        client = None

        def revoked() -> bool:
            if self.tool_gate.is_run_revoked(run_id) or (is_current is not None and not is_current()):
                return True
            try:
                saved = self.store.get_task(task.task_id)
                return (saved is not None and saved.run_id != run_id) or self.store.privacy_epoch() != snapshot_epoch
            except sqlite3.Error:
                return True

        def finish(
            status: str, registered: tuple[ArtifactRecord, ...] = (), after_seq: int | None = None
        ) -> EngineTaskResult:
            evidence = {
                "denied": EvidenceState.DENIED,
                "completed": EvidenceState.VERIFIED,
            }.get(status, EvidenceState.UNKNOWN)
            result = EngineTaskResult(
                task_id=task.task_id,
                run_id=run_id,
                thread_id=thread_id,
                status=status,
                final_text=final_text if status in ("completed", "incomplete") else "",
                artifacts=registered if status == "completed" else (),
                evidence_state=evidence,
                changed_files=len(changed),
            )
            finished = [
                *transcript,
                {
                    "ts": time.time(),
                    "event": "turn_finished",
                    **(
                        {
                            "registered_after": after_seq,
                            "file_stamps": [list(post_turn_files[Path(a.location)]) for a in registered],
                        }
                        if registered
                        else {}
                    ),
                    "status": status,
                    "final_text": result.final_text[:1500],
                    "artifacts": [a.ref for a in result.artifacts],
                    "changed_files": len(changed),
                },
            ]
            try:
                mirrored = self._mirror_run(run_id, task, thread_id, status, finished, snapshot_epoch)
                current = self.store.get_task(task.task_id)
                # A late run may close its own mirror but cannot replace a newer task.
                saved = None
                if current is None or current.run_id == run_id:
                    saved = self.store.upsert_task(
                        result.as_task(task),
                        expected_privacy_epoch=snapshot_epoch,
                        min_revision=current.revision if current else 0,
                    )
                if registered and (mirrored is None or saved is None):
                    raise ValueError("delivery state declined")
                if registered and result.final_text:
                    reply_seq = self.coord.record_assistant_reply(
                        text=result.final_text,
                        path_kind="slow_brain:codex",
                        matter_id=task.matter_id,
                        task_id=task.task_id,
                        referenced_artifact_ref=registered[-1].ref,
                        expected_privacy_epoch=snapshot_epoch,
                    )
                    if reply_seq is None:
                        raise ValueError("delivery reply declined")
            except sqlite3.Error:
                if registered:
                    raise
                # A retiring session can close its store while the transport drains.
                return EngineTaskResult(task.task_id, run_id, thread_id, "interrupted")
            return result

        try:
            # A repeated call cannot restart or overwrite an accepted run.
            if self.store.get_engine_run(run_id) is not None:
                return EngineTaskResult(task.task_id, run_id, "", "unknown")
            if revoked() or workdir.is_symlink():
                return finish("interrupted")
            workdir.mkdir(parents=True, exist_ok=True)
            root = workdir.resolve(strict=True)
            with _WORKSPACE_LOCK:
                busy = root in _BUSY_WORKSPACES
                if not busy:
                    _BUSY_WORKSPACES.add(root)
                    reserved_workspace = root
            if busy:
                return finish("unknown")
            client = await self._open_client(workdir)
            params = self._thread_params(workdir, instructions=CODEX_USER_FACING_INSTRUCTIONS)
            if resume_thread_id:
                try:
                    res = await client.request(
                        "thread/resume",
                        {**params, "threadId": resume_thread_id},
                        timeout=90.0,
                    )
                except Exception:
                    # Clean rebuild from authoritative StarDive task facts when resume fails.
                    resume_thread_id = None
                    res = await client.request("thread/start", params, timeout=90.0)
            else:
                res = await client.request("thread/start", params, timeout=90.0)

            returned_id = (res.get("thread") or {}).get("id")
            if not isinstance(returned_id, str) or not returned_id.strip():
                raise RuntimeError("codex returned empty thread id")
            if resume_thread_id and returned_id != resume_thread_id:
                return finish("unknown")
            thread_id = returned_id

            if revoked():
                return finish("interrupted")
            pre_turn_files = await asyncio.to_thread(snapshot_workdir, workdir)
            if revoked():
                return finish("interrupted")
            q = client.subscribe(thread_id)
            turn_res = await client.request(
                "turn/start",
                {
                    "threadId": thread_id,
                    "effort": self.effort,
                    "input": [{"type": "text", "text": prompt_text}],
                },
                timeout=90.0,
            )
            turn_id = (turn_res.get("turn") or {}).get("id")
            if not isinstance(turn_id, str) or not turn_id.strip():
                return finish("unknown")
            self._active_clients[task.task_id] = (client, thread_id, turn_id, run_id)

            running_task = replace(
                task,
                status="running",
                evidence_state=EvidenceState.DISPATCHED,
                engine_thread_id=thread_id,
                milestone="慢脑已启动",
            )
            if revoked() or not self.store.upsert_task(
                running_task, expected_privacy_epoch=snapshot_epoch, min_revision=task.revision
            ):
                return finish("interrupted")
            transcript.append({"ts": time.time(), "event": "turn_started", "thread_id": thread_id, "turn_id": turn_id})
            if not self._mirror_run(run_id, task, thread_id, "running", transcript, snapshot_epoch):
                return finish("interrupted")

            last_progress_stage = ""
            last_progress_at = float("-inf")

            async def _emit_progress(
                *,
                stage: str,
                summary: str,
                method: str,
                item_type: str,
            ) -> None:
                nonlocal last_progress_stage, last_progress_at
                if progress_callback is None:
                    return
                now = time.monotonic()
                if stage == last_progress_stage and (now - last_progress_at) < self.progress_throttle_s:
                    return
                last_progress_stage = stage
                last_progress_at = now
                try:
                    cb_res = progress_callback(
                        {
                            "task_id": task.task_id,
                            "run_id": run_id,
                            "method": method,
                            "item_type": item_type,
                            "stage": stage,
                            "summary": summary,
                        }
                    )
                    if inspect.isawaitable(cb_res):
                        await cb_res
                except Exception as exc:
                    _log.debug("codex_progress_callback_err err=%s", type(exc).__name__)

            try:
                async with asyncio.timeout(self.turn_timeout_s):
                    while True:
                        msg = await q.get()
                        if msg is None or revoked():
                            break
                        method = str(msg.get("method") or "")
                        p = msg.get("params") or {}
                        # The subscription scopes the thread, not the turn.
                        # A stale notification cannot prematurely finish this turn.
                        owner = p.get("turnId")
                        foreign = p.get("threadId", thread_id) != thread_id or (owner is not None and owner != turn_id)
                        if "id" in msg and (foreign or owner is None):
                            await client.reply(msg, {"decision": "decline"})
                            denied_in_turn |= not foreign
                            continue
                        if foreign:
                            continue
                        if method == "turn/completed" and (p.get("turn") or {}).get("id") != turn_id:
                            continue
                        if method != "item/agentMessage/delta":
                            transcript.append({"ts": time.time(), "method": method})
                        if method == "error" and p.get("willRetry") is not True:
                            turn_status = "failed"
                            break

                        if "id" in msg:
                            cmd_norm = _normalize_command_text(p.get("command"), dict(p))
                            req = EngineApprovalRequest(
                                method=method,
                                command=cmd_norm,
                                reason=str(p.get("reason") or ""),
                                raw_params=dict(p),
                            )
                            decision = (
                                await approval_callback(req)
                                if approval_callback is not None
                                else await self._default_approval(req)
                            )
                            transcript.append(
                                {
                                    "ts": time.time(),
                                    "event": "approval",
                                    "method": method,
                                    "approved": decision.approved,
                                    "reason": decision.reason,
                                }
                            )
                            if decision.approved and not revoked():
                                await client.reply(msg, decision.response_payload or {"decision": "accept"})
                            else:
                                denied_in_turn = True
                                await client.reply(msg, {"decision": "decline"})
                            continue

                        if method == "item/started":
                            item = p.get("item") or {}
                            itype = str(item.get("type") or "")
                            summary = _CODEX_STAGE_SUMMARIES.get(itype)
                            if summary is not None:
                                await _emit_progress(
                                    stage=itype,
                                    summary=summary,
                                    method=method,
                                    item_type=itype,
                                )
                            continue

                        if method == "item/agentMessage/delta":
                            await _emit_progress(
                                stage="agentMessage",
                                summary=_CODEX_STAGE_SUMMARIES["agentMessage"],
                                method=method,
                                item_type="agentMessage",
                            )
                            continue

                        if method == "item/completed":
                            item = p.get("item") or {}
                            itype = str(item.get("type") or "")
                            if owner != turn_id:
                                if itype in ("artifactDelivered", "fileChange"):
                                    delivered_files.append({})
                                continue
                            if itype == "agentMessage" and item.get("status") in (None, "completed"):
                                text = item.get("text")
                                if isinstance(text, str) and text.strip():
                                    if item.get("phase") == "final_answer":
                                        final_text = text.strip()
                                    elif item.get("phase") is None:
                                        unphased_text = text.strip()
                            elif itype in ("artifactDelivered", "fileChange"):
                                delivered_files.extend(_declared_files(item))
                            elif itype == "commandExecution":
                                code = item.get("exitCode")
                                command_succeeded |= (
                                    item.get("status") == "completed"
                                    and type(code) is int
                                    and code == 0
                                    and item.get("error") is None
                                )
                            if progress_callback is not None:
                                try:
                                    cb_res = progress_callback(
                                        {
                                            "task_id": task.task_id,
                                            "run_id": run_id,
                                            "method": method,
                                            "item_type": itype,
                                        }
                                    )
                                    if inspect.isawaitable(cb_res):
                                        await cb_res
                                except Exception as exc:
                                    _log.debug("codex_progress_callback_err err=%s", type(exc).__name__)

                        if method == "turn/completed":
                            turn_obj = p.get("turn") or {}
                            raw_status = turn_obj.get("status")
                            if raw_status in ("interrupted", "cancelled"):
                                turn_status = "interrupted"
                            elif raw_status == "failed" or turn_obj.get("error") is not None:
                                turn_status = "failed"
                            elif raw_status in ("completed", "timeout", "denied"):
                                turn_status = raw_status
                            break
            except TimeoutError:
                turn_status = "timeout"
                transcript.append({"ts": time.time(), "event": "turn_timeout", "timeout_s": self.turn_timeout_s})
                try:
                    await self.interrupt_task(task)
                except Exception as exc:
                    _log.debug("codex_timeout_interrupt_err err=%s", type(exc).__name__)

            # Freeze the candidate set at the terminal event. A late write during
            # close cannot create a candidate or replace the bytes we will verify.
            post_turn_files = await asyncio.to_thread(snapshot_workdir, workdir)
            changed = {p for p, meta in post_turn_files.items() if pre_turn_files.get(p) != meta}
            closing, client = client, None
            await closing.close()
            if turn_status != "timeout" and revoked():
                return finish("interrupted")
            if denied_in_turn:
                turn_status = "denied"
            if workdir.resolve(strict=True) != root:
                return finish("unknown")
            if turn_status == "completed":
                final_text = final_text or unphased_text
                claims = await asyncio.to_thread(
                    prepare_delivery,
                    task,
                    workdir,
                    {p: post_turn_files[p] for p in changed},
                    delivered_files,
                    command_succeeded,
                )
                if revoked():
                    return finish("interrupted")
                if claims:
                    # No await, filesystem scan or asynchronous callback inside
                    # the transaction. Any rejected write discards the batch.
                    with self.coord.delivery_batch(task) as (after_seq, batch):
                        live = self.store.get_engine_run(run_id)
                        current = self.store.get_task(task.task_id)
                        if (
                            revoked()
                            or current is None
                            or current.status != "running"
                            or live is None
                            or live.revoked
                            or live.status != "running"
                            or live.task_id != task.task_id
                            or live.thread_id != thread_id
                        ):
                            self.tool_gate.revoke_run(run_id)
                            raise ValueError("delivery revoked")
                        register_delivery(self.coord, task, claims, batch)
                        result = finish("completed", tuple(batch), after_seq)
                        pending = asyncio.current_task()
                        if pending is not None and pending.cancelling():
                            raise asyncio.CancelledError
                        if revoked() or delivery_result(task, result, workdir, self.coord) != result:
                            raise ValueError("delivery ownership changed")
                    return result
                if claims == {} and is_codex_usable_outline(final_text):
                    turn_status = "incomplete"
                else:
                    turn_status = "unknown"
        except asyncio.CancelledError:
            self.tool_gate.revoke_run(run_id)
            finish("interrupted")
            raise
        except Exception as exc:
            _log.warning("codex_turn_failed err=%s", type(exc).__name__)
            turn_status = "interrupted" if revoked() else "denied" if denied_in_turn else "unknown"
        finally:
            active = self._active_clients.get(task.task_id)
            if active and active[3] == run_id:
                self._active_clients.pop(task.task_id)
            try:
                if client is not None:
                    await client.close()
            except Exception as exc:
                _log.debug("codex_close_failed err=%s", type(exc).__name__)
            finally:
                if reserved_workspace is not None:
                    with _WORKSPACE_LOCK:
                        _BUSY_WORKSPACES.discard(reserved_workspace)
        return finish(turn_status)

    def _mirror_run(
        self,
        run_id: str,
        task: TaskRecord,
        thread_id: str,
        status: str,
        transcript: list[dict[str, Any]],
        privacy_epoch: int,
    ) -> EngineRunRecord | None:
        """Persist StarDive's own encrypted mirror copy of the Codex run."""
        return self.store.save_engine_run(
            EngineRunRecord(
                run_id=run_id,
                task_id=task.task_id,
                matter_id=task.matter_id,
                engine_kind=self.engine_kind,
                thread_id=thread_id,
                status=status,
                transcript=list(transcript),
                revoked=status in ("timeout", "interrupted", "denied", "unknown", "incomplete"),
                privacy_epoch=privacy_epoch,
            ),
            expected_privacy_epoch=privacy_epoch,
        )

    async def steer_task(self, task: TaskRecord, instruction: str) -> bool:
        """Cache-preserving mid-task steer via Codex `turn/steer`."""
        entry = self._active_clients.get(task.task_id)
        if entry is None or (task.run_id and entry[3] != task.run_id):
            return False
        client, thread_id, turn_id, _ = entry
        await client.request(
            "turn/steer",
            {
                "threadId": thread_id,
                "turnId": turn_id,
                "input": [{"type": "text", "text": instruction}],
            },
            timeout=30.0,
        )
        return True

    async def interrupt_task(self, task: TaskRecord) -> bool:
        """Two-step hard stop: revoke local tool authority + turn/interrupt + clean background terminals."""
        entry = self._active_clients.get(task.task_id)
        if entry is None or (task.run_id and entry[3] != task.run_id):
            return False
        client, thread_id, turn_id, run_id = entry
        # Step 0: immediately revoke tool-gate authority & invalidate desktop observations.
        self.tool_gate.revoke_run(run_id)
        self.coord.invalidate_observations("engine_interrupt", target_id=task.target_id)
        # Step 1: interrupt active Codex turn.
        await client.request("turn/interrupt", {"threadId": thread_id, "turnId": turn_id}, timeout=15.0)
        # Step 2: clean any background terminal processes Codex spawned (proven required in verify_stop.py).
        try:
            await client.request("thread/backgroundTerminals/clean", {"threadId": thread_id}, timeout=15.0)
        except Exception as exc:
            _log.debug("codex_background_terminal_clean_err err=%s", type(exc).__name__)
        return True
