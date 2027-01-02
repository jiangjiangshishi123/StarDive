"""Finalize a native run's file set, keeping visible copies and registration in agreement."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path

from freefall.stardive.agent_os.delivery_identity import delivery_identity
from freefall.stardive.agent_os.models import ArtifactRecord
from freefall.stardive.engines.base import sha256_file
from freefall.stardive.engines.native.outputs import IncompleteDelivery, OutputTarget, select_outputs
from freefall.stardive.engines.native.protocol import ToolContext
from freefall.stardive.engines.native.tools import learn_registered_artifact, validate_artifact_file

_log = logging.getLogger(__name__)


@dataclass
class DeliveryTarget:
    resolve: Callable[[], tuple[Path | None, str]]
    current: Callable[[], bool]
    directory: Path | None = None
    label: str = ""
    published: tuple[Path, ...] | None = None
    requested: bool = False


class DeliveryRevoked(Exception):
    """The original request is no longer allowed to publish."""


def _stamp(path: Path) -> tuple[int, ...]:
    # A directory can be moved and replaced with a link back to the exact
    # same files. Neither commit nor cleanup may follow that redirection.
    parents = (parent.lstat() for parent in path.parents)
    chain = tuple(value for parent in parents for value in (parent.st_dev, parent.st_ino, parent.st_mode))
    stat = path.lstat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, *chain)


def _checked_files(
    ctx: ToolContext,
    targets: tuple[OutputTarget, ...],
    changed: set[Path],
) -> list[ArtifactRecord]:
    root = ctx.workdir.resolve()
    explicit = ctx.pending_outputs
    candidates = []
    for path in explicit or sorted(changed):
        if path not in changed or not path.is_relative_to(root) or path.is_symlink() or path.resolve() != path:
            continue
        if not any(target.accepts(path) for target in targets):
            continue
        if explicit and explicit[path] is None:
            continue
        stamp = _stamp(path)
        if not validate_artifact_file(path)[0]:
            continue
        if path.suffix.lower() in (".csv", ".md", ".txt", ".html", ".htm"):
            # A renamed Office archive or binary is not a text file. Leave text
            # encoding and single-column CSV choices to the author.
            with path.open("rb") as stream:
                head = stream.read(1024)
            if head.startswith((b"PK\x03\x04", b"%PDF-", b"\xff\xd8\xff", b"\x89PNG")):
                continue
            if b"\0" in head and not head.startswith((b"\xff\xfe", b"\xfe\xff")):
                continue
        digest = sha256_file(path)
        if stamp != _stamp(path):
            continue
        if explicit:
            candidate = explicit[path]
            if candidate is not None and candidate.content_hash == digest:
                candidates.append(candidate)
        else:
            candidates.append(
                ArtifactRecord(
                    artifact_id="",
                    version=0,
                    matter_id=ctx.task.matter_id,
                    task_id=ctx.task.task_id,
                    artifact_type=path.suffix[1:].lower(),
                    title=path.stem,
                    location=str(path),
                    content_hash=digest,
                    verification_status="candidate",
                    privacy_epoch=ctx.privacy_epoch,
                )
            )
    files = select_outputs(targets, candidates)
    identities = {_stamp(Path(a.location))[:2] for a in files}
    if len(identities) != len(files):
        raise IncompleteDelivery("多个结果指向同一份文件，请确认各份成品。")
    # The provider may give separate requested outputs the same optional ID.
    # Neither can safely claim that version chain. Let the store assign both.
    counts = Counter(item.artifact_id for item in files if item.artifact_id)
    return [replace(item, artifact_id="") if counts[item.artifact_id] > 1 else item for item in files]


def _publish_copy(source: Path, folder: Path, temp: Path, digest: str, require_current: Callable[[], None]) -> Path:
    """The finished copy appears under a free name without ever replacing an existing entry."""
    shutil.copy2(source, temp)
    if sha256_file(temp) != digest:
        raise IncompleteDelivery(f"「{source.name}」在复制期间有变化，请重新核实。")
    identity = _stamp(temp)[:2]
    require_current()
    dest = folder / source.name
    number = 2
    while True:
        try:
            os.link(temp, dest)
            break
        except FileExistsError:
            dest = folder / f"{source.stem}_{number}{source.suffix}"
            number += 1
    temp.unlink()
    if _stamp(dest)[:2] != identity:
        raise IncompleteDelivery("可见副本已被替换，请核实交付目录。")
    return dest


def _revision_binding(ctx: ToolContext, path: Path) -> str:
    try:
        if not ctx.allow_history or ctx.coordinator.store.revision_generation() is None:
            return ""
        identity = delivery_identity(path)
        if not identity:
            _log.debug("revision_delivery_identity_unavailable")
        return identity
    except Exception as exc:
        _log.debug("revision_delivery_identity_failed err=%s", type(exc).__name__)
        return ""


@contextmanager
def verified_outputs(
    ctx: ToolContext,
    targets: tuple[OutputTarget, ...],
    changed: set[Path],
    target: DeliveryTarget | None,
    require_current: Callable[[], None],
    can_learn: Callable[[], bool],
) -> Iterator[list[ArtifactRecord]]:
    """Copy and hash before registration. Undo only our unchanged copies on failure."""
    copies: dict[Path, tuple[tuple[int, ...], str]] = {}
    require_current()
    files = _checked_files(ctx, targets, changed)
    try:
        if target:
            require_current()
            target.directory, target.label = target.resolve()
        if target and target.directory is not None:
            require_current()
            target.directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.directory, prefix=".stardive-") as tmp:
                for item in files:
                    require_current()
                    dest = _publish_copy(
                        Path(item.location), target.directory, Path(tmp) / "file", item.content_hash, require_current
                    )
                    copies[dest] = (_stamp(dest), item.content_hash)

        stamps = {dest: stamp for dest, (stamp, _) in copies.items()}
        for item in files:
            path = Path(item.location)
            stamps[path] = _stamp(path)
            if path.resolve() != path or sha256_file(path) != item.content_hash:
                raise IncompleteDelivery(f"「{path.name}」在核验后有变化，请重新确认。")
        for dest, (stamp, digest) in copies.items():
            if _stamp(dest) != stamp or sha256_file(dest) != digest:
                raise IncompleteDelivery("可见副本发生了变化，请核实交付目录。")
        require_current()
        # Bind to the verified versions before entering the transaction. A later
        # replacement must never become the new identity, even with identical bytes.
        paths = tuple(copies) or tuple(Path(item.location) for item in files)
        bindings = [(path, _revision_binding(ctx, path)) for path in paths]
        with ctx.coordinator.artifact_batch(ctx.task, files) as registered:
            require_current()
            yield registered
            # Re-stat only. Hashing and large copies stay outside the transaction.
            if any(_stamp(path) != stamp for path, stamp in stamps.items()):
                raise IncompleteDelivery("文件在登记期间有变化，交付中断，请重新确认。")
        if target:
            target.published = tuple(copies)
    except BaseException:
        for dest, (stamp, digest) in copies.items():
            with suppress(OSError):
                if _stamp(dest) == stamp and sha256_file(dest) == digest and _stamp(dest) == stamp:
                    dest.unlink()
        raise

    # The transaction has committed and rollback is no longer possible. A learning
    # failure cannot turn that into another publication or trigger another turn.
    batch_refs = {ref for item in registered for ref in (item.artifact_id, item.ref)}
    for art, (path, identity) in zip(registered, bindings, strict=True):
        if identity:
            # A sibling is not a previous, user-reviewed version. Keep the
            # actual registration intact, including legitimate older links.
            prior = replace(art, derived_from="") if art.derived_from in batch_refs else art
            learn_registered_artifact(ctx, prior, path, current=can_learn, delivery_identity=identity)
