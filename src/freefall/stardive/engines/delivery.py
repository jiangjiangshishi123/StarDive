"""Evidence required to publish a slow-brain file delivery."""

from __future__ import annotations

import asyncio
import os
import re
import stat
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from freefall.stardive.agent_os.conversation import ConversationCoordinator
from freefall.stardive.agent_os.models import ArtifactRecord, EvidenceState, TaskRecord
from freefall.stardive.engines.base import EngineTaskResult, sha256_file
from freefall.stardive.engines.document_evidence import document_structure_matches

_IGNORED = {".git", ".codex", "__pycache__", ".venv", "node_modules"}
_FORMATS = {
    r"pptx?|幻灯片|演示文稿": {".pptx"},
    r"pdf": {".pdf"},
    r"word|docx": {".docx"},
    r"excel|xlsx": {".xlsx"},
    r"csv": {".csv"},
    r"html|网页": {".html", ".htm"},
    r"markdown": {".md", ".markdown"},
    r"脚本|代码|程序": set(
        ".py .js .ts .jsx .tsx .sh .bash .zsh .ps1 .bat .cmd .sql .swift .rs .c .cpp .cs .go .java .kt .rb .lua .r .php".split()
    ),
}
_KNOWN_OUTPUTS = set().union(*_FORMATS.values(), {".txt", ".json", ".xml", ".zip", ".png", ".jpg", ".svg", ".css"})
_CHINESE_COUNTS = {word: number for number, word in enumerate("一二三四五六七八九十", 1)}
_OUTPUT_VERB = re.compile(r"导出|另存|转换|转成|转为|保存为|制作|生成|编写|输出|做|写")
_FILE_COUNT = re.compile(r"([0-9]+|[两一二三四五六七八九十百千几多若干]+)\s*(?:份|个)\s*$")


def _output_request(goal: str) -> str:
    # Only the prefix before the first output verb can be discarded as source
    # context. Later verbs introduce additional required outputs.
    clauses = _OUTPUT_VERB.split(goal.lower())
    return "\n".join(clauses[1:] or clauses).strip()


def _required_count(output: str, pattern: str) -> int | None:
    """Count explicit file quantities by format, never pages or slides."""
    required = 0
    for clause in output.splitlines():
        mentions = list(re.finditer(rf"(?<![a-z])(?:{pattern})(?![a-z])", clause))
        if not mentions:
            continue
        quantity = 0
        for mention in mentions:
            count = _FILE_COUNT.search(clause[: mention.start()])
            if not count:
                continue
            raw = count[1].replace("两", "二")
            n = int(raw) if raw.isdecimal() else _CHINESE_COUNTS.get(raw, 0)
            if n < 1:
                return None
            quantity += n
        # Repeating a format in a filename or description is not a new request.
        required += max(1, quantity)
    return required


def _named_outputs(output: str) -> set[str]:
    # Explicit filenames distinguish two required files of the same format.
    quote = r"""["'“‘「《]([^"'”’」》\n]+)["'”’」》]"""
    names = set(re.findall(quote, output))
    unquoted = re.sub(quote, " ", output)
    names.update(re.split(r"[\s、，,和与及]+", unquoted))
    return {Path(name).name for name in names if Path(name).suffix in _KNOWN_OUTPUTS}


def _matches_goal(goal: str, files: set[Path]) -> bool:
    output = _output_request(goal)
    if not files or not _named_outputs(output).issubset(p.name.lower() for p in files):
        return False
    suffixes = [p.suffix.lower() for p in files]
    if not _KNOWN_OUTPUTS.issuperset(suffixes):
        return False
    for pattern, allowed in _FORMATS.items():
        needed = _required_count(output, pattern)
        if needed is None or sum(suffix in allowed for suffix in suffixes) < needed:
            return False
    return True


def _workspace_path(workdir: Path, name: str) -> Path | None:
    """Never follow an engine-supplied path out of the run's workspace."""
    if not isinstance(name, str) or not name.strip() or workdir.is_symlink():
        return None
    path = workdir / name
    try:
        relative = path.relative_to(workdir)
        if ".." in relative.parts or _IGNORED.intersection(relative.parts):
            return None
        if path.resolve(strict=True) != workdir.resolve(strict=True) / relative:
            return None
        if not path.is_file() or path.stat().st_nlink != 1:
            return None
    except (ValueError, OSError, RuntimeError):
        return None
    return path


def snapshot_workdir(workdir: Path) -> dict[Path, tuple[int, int, int]]:
    files: dict[Path, tuple[int, int, int]] = {}
    if workdir.is_symlink():
        return files
    for root, dirs, names in os.walk(workdir):
        dirs[:] = [d for d in dirs if d not in _IGNORED]
        for name in names:
            path = Path(root) / name
            st = path.stat(follow_symlinks=False)
            if stat.S_ISREG(st.st_mode) and st.st_nlink == 1:
                files[path] = (st.st_ino, st.st_mtime_ns, st.st_size)
    return files


async def register_delivery(
    coord: ConversationCoordinator,
    task: TaskRecord,
    workdir: Path,
    changed: set[Path],
    declarations: list[dict[str, Any]],
    revoked: Callable[[], bool],
) -> tuple[ArtifactRecord, ...]:
    """Check every claim before publishing any of them, including multi-file outputs."""
    if not declarations:
        # A tool may write the exact user-named target without emitting a fileChange.
        # Otherwise a directory diff alone cannot distinguish output from scratch files.
        names = _named_outputs(_output_request(task.goal))
        declarations = [{"path": str(p)} for p in changed if p.name.lower() in names]
        if len(declarations) != len(names):
            return ()
    claims: dict[Path, dict[str, Any]] = {}
    ids: dict[str, Path] = {}
    for item in declarations:
        path = _workspace_path(workdir, item.get("path", ""))
        if path is None or path not in changed or path.stat().st_size == 0:
            return ()
        if any(item.get(key, getattr(task, key)) != getattr(task, key) for key in ("task_id", "run_id", "matter_id")):
            return ()
        if not _matches_goal(str(item.get("artifact_type") or ""), {path}):
            return ()
        aid = item.get("artifact_id")
        if aid is not None:
            if not isinstance(aid, str) or not aid or aid != aid.strip() or ids.setdefault(aid, path) != path:
                return ()
            previous = coord.store.get_artifact(aid)
            if previous and (previous.matter_id != task.matter_id or previous.task_id != task.task_id):
                return ()
            if path in claims and claims[path].get("artifact_id", aid) != aid:
                return ()
        if origin := item.get("derived_from"):
            source = coord.store.get_artifact_by_ref(origin)
            if source is None or source.matter_id != task.matter_id:
                return ()
        claims[path] = {**claims.get(path, {}), **item}
    if not _matches_goal(task.goal, set(claims)):
        return ()

    # No database writes in the worker. Cancellation or revoked authority during
    # a large file read must prevent publication even if the read finishes.
    def verify_files() -> dict[Path, str]:
        hashes = {}
        for path in claims:
            before = path.stat()
            if not document_structure_matches(path):
                return {}
            digest = sha256_file(path)
            after = path.stat()
            if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
            ) or claims[path].get("content_hash", digest) != digest:
                return {}
            hashes[path] = digest
        return hashes

    hashes = await asyncio.to_thread(verify_files)
    if revoked() or not hashes:
        return ()
    registered = []
    for path, item in claims.items():
        artifact = coord.register_artifact(
            artifact_id=item.get("artifact_id"),
            matter_id=task.matter_id,
            task_id=task.task_id,
            artifact_type=str(item.get("artifact_type") or path.suffix.lstrip(".") or "file"),
            title=str(item.get("title") or path.stem),
            location=str(path),
            content_hash=hashes[path],
            derived_from=str(item.get("derived_from") or ""),
            verification_status="verified",
            summary=str(item.get("summary") or ""),
            expected_privacy_epoch=task.privacy_epoch,
        )
        if artifact is None:
            return ()
        registered.append(artifact)
    return tuple(registered)


def delivery_result(
    task: TaskRecord, result: EngineTaskResult, workdir: Path, coord: ConversationCoordinator
) -> EngineTaskResult:
    """Fail closed at the engine boundary even when a provider returns conflicting evidence."""
    unknown = EngineTaskResult(task.task_id, task.run_id, "", "unknown")
    if not isinstance(result, EngineTaskResult) or result.task_id != task.task_id or result.run_id != task.run_id:
        return unknown
    if type(result.changed_files) is int and result.changed_files > 0:
        unknown = replace(unknown, changed_files=result.changed_files)
    if result.evidence_state == EvidenceState.DENIED or result.status == "denied":
        return replace(unknown, status="denied", evidence_state=EvidenceState.DENIED)
    if result.status in ("failed", "timeout", "interrupted", "cancelled"):
        return replace(unknown, status="interrupted" if result.status == "cancelled" else result.status)
    if (
        result.status != "completed"
        or result.evidence_state != EvidenceState.VERIFIED
        or not result.thread_id
        or result.error
        or not result.artifacts
    ):
        return unknown
    # Native runs already hashed these files, after the client closed. Bind the
    # returned records back to that exact run without reading large files twice.
    run = coord.store.get_engine_run(task.run_id)
    if not (
        run
        and run.engine_kind == task.engine_kind
        and run.status == "completed"
        and not run.revoked
        and run.thread_id == result.thread_id
        and run.task_id == task.task_id
        and run.matter_id == task.matter_id
        and run.privacy_epoch == task.privacy_epoch
        and run.transcript
        and run.transcript[-1].get("event") == "turn_finished"
        and run.transcript[-1].get("status") == "completed"
        and all(isinstance(a, ArtifactRecord) for a in result.artifacts)
        and run.transcript[-1].get("artifacts") == [a.ref for a in result.artifacts]
    ):
        return unknown
    files = set()
    for artifact in result.artifacts:
        if (
            artifact.task_id != task.task_id
            or artifact.matter_id != task.matter_id
            or artifact.privacy_epoch != task.privacy_epoch
            or artifact.created_at < task.updated_at
            or not re.fullmatch(r"[0-9a-f]{64}", artifact.content_hash)
            or artifact.verification_status != "verified"
            or coord.store.get_artifact(artifact.artifact_id) != artifact
        ):
            return unknown
        path = _workspace_path(workdir, artifact.location)
        if path is None or not path.stat().st_size:
            return unknown
        files.add(path)
    return result if _matches_goal(task.goal, files) else unknown
