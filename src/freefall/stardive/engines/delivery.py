"""Evidence required to publish a slow-brain file delivery."""

from __future__ import annotations

import os
import re
import shutil
import stat
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from freefall.stardive.agent_os.conversation import ConversationCoordinator
from freefall.stardive.agent_os.models import ArtifactRecord, EvidenceState, TaskRecord
from freefall.stardive.engines.base import EngineTaskResult, sha256_file
from freefall.stardive.engines.document_evidence import document_structure_matches

_IGNORED = {".git", ".codex", "__pycache__", ".venv", "node_modules", "tmp", "temp", "scratch"}
_SCRIPTS = set(
    ".py .js .ts .jsx .tsx .sh .bash .zsh .ps1 .bat .cmd .sql .swift .rs .c .cpp .cs .go .java .kt .rb .lua .r .php".split()
)
_FORMATS = {
    r"pptx?|幻灯片|演示文稿": {".pptx"},
    r"pdf": {".pdf"},
    r"word|docx": {".docx"},
    r"excel|xlsx": {".xlsx"},
    r"csv": {".csv"},
    r"html|网页": {".html", ".htm"},
    r"markdown": {".md", ".markdown"},
    r"脚本|代码|程序": _SCRIPTS,
}
_KNOWN_OUTPUTS = set().union(*_FORMATS.values(), {".txt", ".json", ".xml", ".zip", ".png", ".jpg", ".svg", ".css"})
_DOCUMENTS = set().union(*_FORMATS.values()) - _SCRIPTS
_CHINESE_COUNTS = {word: number for number, word in enumerate("一二三四五六七八九十", 1)}
_OUTPUT_VERB = re.compile(r"导出|另存|转换|转成|转为|保存为|制作|生成|编写|输出|做|写")
_FILE_COUNT = re.compile(r"([0-9]+|[两一二三四五六七八九十百千几多若干]+)\s*(?:份|个)\s*[^，,、和与及\n]{0,20}$")
_NEGATIVE = re.compile(r"(?:不要|不需要|无需|不用|别再|不必)[^，,。；;\n]*")
_SOURCE = re.compile(r"(?:基于|根据|依据|按照|参照|参考)[^，,。；;\n]*")


def _output_request(goal: str) -> str:
    # A source or a negative clause may follow a requested output. Keep later
    # output verbs, including repetitions that ask for another file.
    positive = _NEGATIVE.sub("", goal.lower())
    clauses = _OUTPUT_VERB.split(positive)
    return "\n".join(_SOURCE.sub("", c) for c in (clauses[1:] or clauses)).strip()


def _required_count(output: str, pattern: str) -> int | None:
    """Count explicit file quantities by format, never pages or slides."""
    required = 0
    for clause in output.splitlines():
        mentions = list(re.finditer(rf"(?<![a-z])(?:{pattern})(?![a-z])", clause))
        if not mentions:
            continue
        quantity = 0
        previous = 0
        for mention in mentions:
            count = _FILE_COUNT.search(clause[previous : mention.start()])
            previous = mention.end()
            if not count:
                continue
            raw = count[1].replace("两", "二")
            n = int(raw) if raw.isdecimal() else _CHINESE_COUNTS.get(raw, 0)
            if n < 1:
                return None
            quantity += n
        required += max(1, quantity)
    return required


def _named_outputs(output: str) -> set[str]:
    # Explicit filenames distinguish two required files of the same format.
    quote = r"""["'“‘「《]([^"'”’」》\n]+)["'”’」》]"""
    names = set(re.findall(quote, output))
    unquoted = re.sub(quote, " ", output)
    names.update(re.split(r"[\s、，,。；;和与及]+", unquoted))
    return {Path(name).name for name in names if Path(name).suffix in _KNOWN_OUTPUTS}


@dataclass(frozen=True)
class _Targets:
    names: set[str]
    groups: list[tuple[set[str], int]]
    excluded: set[str]

    @classmethod
    def parse(cls, goal: str) -> _Targets:
        output = _output_request(goal)
        names = _named_outputs(output)
        groups = []
        for pattern, suffixes in _FORMATS.items():
            count = _required_count(output, pattern)
            named = sum(Path(name).suffix in suffixes for name in names)
            if count is None or count or named:
                groups.append((suffixes, -1 if count is None else max(count, named)))
        negative = "\n".join(_NEGATIVE.findall(goal.lower()))
        excluded = {ext for pat, exts in _FORMATS.items() if _required_count(negative, pat) for ext in exts}
        return cls(names, groups, excluded)

    def includes(self, path: Path) -> bool:
        if path.name.lower() in self.names:
            return True
        return any(path.suffix.lower() in allowed for allowed, _ in self.groups)

    def matches(self, files: set[Path]) -> bool:
        names = [p.name.lower() for p in files]
        if not files or any(names.count(name) != 1 for name in self.names):
            return False
        for path in files:
            suffix = path.suffix.lower()
            if suffix not in _KNOWN_OUTPUTS or suffix in self.excluded:
                return False
            if (self.names or self.groups) and not self.includes(path):
                return False
        return all(sum(p.suffix.lower() in allowed for p in files) == count for allowed, count in self.groups)

    def discover(self, claimed: set[Path], changed: set[Path], command_succeeded: bool) -> set[Path]:
        # Explicit names and current-turn declarations can disambiguate a
        # changed file. Never choose arbitrarily between equivalent candidates.
        selected = set(claimed)
        for name in self.names:
            if not any(p.name.lower() == name for p in selected):
                selected.update(p for p in changed if p.name.lower() == name)
        if command_succeeded:
            for allowed, count in self.groups:
                if sum(p.suffix.lower() in allowed for p in selected) < count:
                    selected.update(p for p in changed if p.suffix.lower() in allowed)
        return selected if self.matches(selected) else set()


def _workspace_path(workdir: Path, name: str) -> Path | None:
    """Normalize parent aliases only. Never traverse a link in the workspace."""
    if not isinstance(name, str) or not name.strip() or workdir.is_symlink():
        return None
    try:
        root = workdir.resolve(strict=True)
        path = workdir / name
        relative = path.relative_to(workdir if path.is_relative_to(workdir) else root)
        if not relative.parts or _ignored(relative):
            return None
        path = root
        for part in relative.parts:
            path /= part
            if path.is_symlink():
                return None
        info = path.stat(follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or path.resolve(strict=True) != path:
            return None
    except (ValueError, OSError, RuntimeError):
        return None
    return path


def _ignored(relative: Path) -> bool:
    return any(part.startswith((".", "~")) or part.lower() in _IGNORED for part in relative.parts) or bool(
        re.search(r"\.(?:tmp|temp|part)\.", relative.name, re.I)
    )


def _stamp(st: os.stat_result) -> tuple[int, int, int, int]:
    return st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size


def _snapshot_failed(exc: OSError) -> None:
    # An incomplete initial scan could make a pre-existing output look new.
    raise exc


def snapshot_workdir(workdir: Path) -> dict[Path, tuple[int, int, int, int]]:
    files = {}
    if workdir.is_symlink():
        raise ValueError("invalid workspace")
    canonical = workdir.resolve(strict=True)
    for root, dirs, names in os.walk(canonical, onerror=_snapshot_failed):
        dirs[:] = [d for d in dirs if not _ignored(Path(d)) and not (Path(root) / d).is_symlink()]
        for name in names:
            if _ignored(Path(name)):
                continue
            path = Path(root) / name
            st = path.stat(follow_symlinks=False)
            if stat.S_ISREG(st.st_mode):
                files[path] = _stamp(st)
    return files


def prepare_delivery(
    task: TaskRecord,
    workdir: Path,
    changed: dict[Path, tuple[int, int, int, int]],
    declarations: list[dict[str, Any]],
    command_succeeded: bool,
) -> dict[Path, dict[str, Any]] | None:
    """Select and verify the complete batch in a worker, without writing to SQLite."""
    targets = _Targets.parse(task.goal)
    claims: dict[Path, dict[str, Any]] = {}
    ids: dict[str, Path] = {}
    for item in declarations:
        name = item.get("path")
        if not isinstance(name, str) or not name.strip():
            return None
        candidate = Path(name)
        if item.get("type") == "fileChange" and not targets.includes(candidate):
            # A scratch script can disappear before the turn ends. A missing
            # document or an explicit artifactDelivered must still fail closed.
            if candidate.suffix.lower() not in _DOCUMENTS and (
                targets.groups or targets.names or candidate.suffix.lower() in _SCRIPTS
            ):
                continue
        path = _workspace_path(workdir, name)
        if path is None or path not in changed or item.get("deleted"):
            return None
        if item.get("type") == "fileChange" and (targets.groups or targets.names) and not targets.includes(path):
            continue
        if any(item.get(key, getattr(task, key)) != getattr(task, key) for key in ("task_id", "run_id", "matter_id")):
            return None
        if not _Targets.parse(str(item.get("artifact_type") or "")).matches({path}):
            return None
        aid = item.get("artifact_id")
        if aid is not None and (
            not isinstance(aid, str) or not aid or aid != aid.strip() or ids.setdefault(aid, path) != path
        ):
            return None
        previous = claims.get(path, {})
        for key in ("artifact_id", "content_hash", "derived_from"):
            if key in previous and key in item and previous[key] != item[key]:
                return None
        claims[path] = {**previous, **item}

    selected = targets.discover(set(claims), set(changed), command_succeeded)
    if not selected:
        # An empty selection permits a substantive outline only when there
        # was no conflicting delivery claim, including after helper cleanup.
        return None if claims else {}
    for path in sorted(selected - claims.keys()):
        claims[path] = {}

    for path, item in claims.items():
        if (
            _workspace_path(workdir, str(path)) != path
            or not changed[path][-1]
            or _stamp(path.stat()) != changed[path]
            or not document_structure_matches(path)
        ):
            return None
        digest = sha256_file(path)
        if _stamp(path.stat()) != changed[path] or item.get("content_hash", digest) != digest:
            return None
        item["content_hash"] = digest
    return claims


def register_delivery(
    coord: ConversationCoordinator,
    task: TaskRecord,
    claims: dict[Path, dict[str, Any]],
    registered: list[ArtifactRecord],
) -> None:
    """Recheck ownership inside the batch transaction before creating each version."""
    for path, item in claims.items():
        if aid := item.get("artifact_id"):
            previous = coord.store.get_artifact(aid)
            if previous and (previous.matter_id != task.matter_id or previous.task_id != task.task_id):
                raise ValueError("foreign artifact")
        if origin := item.get("derived_from"):
            source = coord.store.get_artifact_by_ref(origin)
            if source is None or source.matter_id != task.matter_id:
                raise ValueError("foreign artifact source")
        artifact = coord.register_artifact(
            artifact_id=item.get("artifact_id"),
            matter_id=task.matter_id,
            task_id=task.task_id,
            run_id=task.run_id,
            artifact_type=str(item.get("artifact_type") or path.suffix.lstrip(".")),
            title=str(item.get("title") or path.stem),
            location=str(path),
            content_hash=item["content_hash"],
            derived_from=str(item.get("derived_from") or ""),
            verification_status="verified",
            summary=str(item.get("summary") or ""),
            expected_privacy_epoch=task.privacy_epoch,
        )
        if artifact is None:
            raise ValueError("artifact registration declined")
        registered.append(artifact)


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
    # Match the exact event range published in the same write transaction.
    # A reused task ID, a newer run or a clock adjustment cannot transfer ownership.
    after = run.transcript[-1].get("registered_after")
    stamps = run.transcript[-1].get("file_stamps")
    current = coord.store.get_task(task.task_id)
    if (
        type(after) is not int
        or not isinstance(stamps, list)
        or len(stamps) != len(result.artifacts)
        or current is None
        or current.run_id != task.run_id
        or current.status != "completed"
        or current.matter_id != task.matter_id
        or current.privacy_epoch != task.privacy_epoch
        or current.engine_thread_id != result.thread_id
        or current.evidence_state != EvidenceState.VERIFIED
    ):
        return unknown
    events = coord.store.list_events(after_seq=after, kinds=("artifact_registered",), limit=len(result.artifacts))
    if len(events) != len(result.artifacts):
        return unknown
    files = set()
    for event, artifact, stamp in zip(events, result.artifacts, stamps, strict=True):
        if (
            artifact.task_id != task.task_id
            or artifact.matter_id != task.matter_id
            or artifact.privacy_epoch != task.privacy_epoch
            or event.task_id != task.task_id
            or event.matter_id != task.matter_id
            or event.privacy_epoch != task.privacy_epoch
            or event.payload.get("run_id") != task.run_id
            or event.payload.get("ref") != artifact.ref
            or event.payload.get("version") != artifact.version
            or event.payload.get("artifact_id") != artifact.artifact_id
            or not re.fullmatch(r"[0-9a-f]{64}", artifact.content_hash)
            or artifact.verification_status != "verified"
            or coord.store.get_artifact(artifact.artifact_id) != artifact
        ):
            return unknown
        path = _workspace_path(workdir, artifact.location)
        try:
            if path is None or list(_stamp(path.stat())) != stamp:
                return unknown
        except OSError:
            return unknown
        files.add(path)
    return result if len(files) == len(result.artifacts) and _Targets.parse(task.goal).matches(files) else unknown


def stage_visible_copies(artifacts: Sequence[ArtifactRecord], workdir: Path, staging: Path) -> list[tuple[Path, str]]:
    """Copy into the destination filesystem and verify bytes before exposing any final name."""
    files = []
    for index, artifact in enumerate(artifacts):
        source = _workspace_path(workdir, artifact.location)
        if source is None:
            raise ValueError("invalid delivery source")
        tmp = staging / str(index)
        with source.open("rb") as src, tmp.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        if sha256_file(tmp) != artifact.content_hash:
            raise ValueError("delivery content changed")
        shutil.copymode(source, tmp)
        files.append((tmp, source.name))
    return files


def publish_visible_copies(staged: list[tuple[Path, str]], target: Path) -> list[Path]:
    """A hard link publishes a complete file exclusively, including across competing copies."""
    published: list[tuple[Path, Path]] = []
    try:
        for tmp, name in staged:
            dest = target / name
            index = 2
            while True:
                try:
                    dest.hardlink_to(tmp)
                    break
                except FileExistsError:
                    dest = target / f"{Path(name).stem}_{index}{Path(name).suffix}"
                    index += 1
            published.append((tmp, dest))
        return [dest for _, dest in published]
    except BaseException:
        for tmp, dest in published:
            with suppress(OSError):
                if os.path.samestat(tmp.stat(), dest.stat(follow_symlinks=False)):
                    dest.unlink()
        raise
