"""Keep the readable matter directory tied to its database across a deferred clear."""

from __future__ import annotations

import logging
import re
import shutil
import sqlite3
import stat
from pathlib import Path

_log = logging.getLogger(__name__)


def _identity(path: Path) -> str:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise OSError("invalid memory export location")
    return f"{info.st_dev}-{info.st_ino}"


class MemoryExports:
    """Only retire the original directory. Never sweep a replacement by path."""

    def __init__(self, database: str, directory: Path) -> None:
        self._database = None if database == ":memory:" else Path(database)
        self._file = _identity(self._database) if self._database else "0-0"
        self.root = directory / "matters"
        self.owner = ""

    def _check_path(self) -> None:
        if self._database is not None and _identity(self._database) != self._file:
            raise OSError("memory database changed")
        _identity(self.root.parent)

    def legacy_owner(self, db: sqlite3.Connection) -> str:
        """Recognize pre-upgrade exports by their original generated matter IDs."""
        ids = tuple(f"-{row[0]}" for row in db.execute("SELECT matter_id FROM os_matters WHERE md_hash != ''"))
        if not ids:
            return ""
        try:
            self._check_path()
            identity = _identity(self.root)
        except FileNotFoundError:
            return ""
        for child in self.root.iterdir():
            if not child.name.endswith(ids) or not stat.S_ISDIR(child.lstat().st_mode):
                raise OSError("unverified legacy memory directory")
        return f"{self._file}-{identity}"

    def bind(self, db: sqlite3.Connection) -> None:
        """Called while writing a verified matter, never during a snapshot."""
        self.root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._check_path()
        self.root.mkdir(mode=0o700, exist_ok=True)
        token = f"{self._file}-{_identity(self.root)}"
        prior = db.execute("SELECT value FROM os_meta WHERE key='export_identity'").fetchone()
        if prior and prior[0] != token:
            raise OSError("memory export directory changed")
        if not prior:
            if any(self.root.iterdir()) and self.legacy_owner(db) != token:
                raise OSError("unverified memory export directory")
            db.execute("INSERT INTO os_meta(key,value) VALUES ('export_identity',?)", (token,))
        self.owner = token

    def detach(self, token: str) -> Path | None:
        """Atomically move the old view out of service, without deleting it."""
        if not re.fullmatch(r"[0-9]+-[0-9]+-[0-9]+-[0-9]+", token) or not token.startswith(self._file + "-"):
            raise OSError("invalid memory export owner")
        self._check_path()
        retired = self.root.with_name(f".matters-clearing-{token}")
        try:
            identity = _identity(retired)
        except FileNotFoundError:
            try:
                identity = _identity(self.root)
            except FileNotFoundError:
                return None
            if token != f"{self._file}-{identity}":
                raise OSError("memory export directory changed") from None
            self.root.rename(retired)
            identity = _identity(retired)
        if token != f"{self._file}-{identity}":
            raise OSError("memory export directory changed")
        return retired

    def suspend_for_clear(self) -> None:
        # A live archive can own the SQLite writer. Retire its visible directory
        # now, but only delete once the same writer has committed the database.
        if self.owner:
            try:
                self.detach(self.owner)
            except OSError as exc:
                _log.warning("memory export retirement deferred err=%s", type(exc).__name__)

    def remove(self, token: str) -> None:
        try:
            retired = self.detach(token)
            if retired is not None:
                shutil.rmtree(retired)
        except OSError as exc:
            _log.warning("memory clear incomplete, export cleanup pending err=%s", type(exc).__name__)
            raise
        if self.owner == token:
            self.owner = ""
