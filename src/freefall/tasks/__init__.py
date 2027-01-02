"""Task store (SQLite): active / queued / done tasks, notes and history."""

from __future__ import annotations

import os
import sqlite3
import stat
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  title TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('active','queued','done')),
  created REAL NOT NULL,
  updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS notes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id INTEGER,
  text TEXT NOT NULL,
  created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS history (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id INTEGER,
  session TEXT,
  kind TEXT NOT NULL,
  text TEXT NOT NULL,
  created REAL NOT NULL
);
"""


@dataclass
class Task:
    id: int
    title: str
    status: str


class TaskStore:
    """`next_id`: where new task ids come from. The brain's Hub passes one
    counter to every app session, so a task id is never reused while the
    brain runs: an MCP client still polling an id from before a reconnect
    gets "unknown task", never a newer task with the same number (public
    #1039). Without it, ids count from 1 in this store (SQLite AUTOINCREMENT)."""

    def __init__(self, path: str | Path = ":memory:", session: str = "", next_id: Callable[[], int] | None = None):
        in_memory = str(path) == ":memory:"
        self._db_path = None if in_memory else str(path)
        if not in_memory:
            db_path = Path(path)
            parent = db_path.parent
            if parent.is_symlink():
                raise PermissionError(f"TaskStore directory must not be a symlink: {parent}")
            for candidate in (
                db_path,
                Path(f"{db_path}-wal"),
                Path(f"{db_path}-shm"),
                Path(f"{db_path}-journal"),
            ):
                if candidate.is_symlink():
                    raise PermissionError(f"TaskStore database file must not be a symlink: {candidate}")
            # Private like the brain's control socket, which shares this folder.
            parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if os.name == "posix":
                uid = os.getuid()
                pstat = os.lstat(parent)
                if not stat.S_ISDIR(pstat.st_mode):
                    raise PermissionError(f"TaskStore parent is not a directory: {parent}")
                if pstat.st_uid != uid:
                    raise PermissionError(f"TaskStore directory is not owned by current user: {parent}")
                if (pstat.st_mode & 0o777) != 0o700:
                    os.chmod(parent, 0o700)
                if db_path.exists():
                    dstat = os.lstat(db_path)
                    if not stat.S_ISREG(dstat.st_mode) or dstat.st_uid != uid:
                        raise PermissionError(f"TaskStore database must be an owner-regular file: {db_path}")
        self.db = sqlite3.connect(str(path))
        try:
            self.db.executescript(SCHEMA)
            if in_memory:
                # The rowid already orders each task's notes by id.
                self.db.execute("CREATE INDEX notes_by_task ON notes(task_id)")
                # Observe reads all open tasks and walks finished IDs backwards.
                self.db.execute("CREATE INDEX tasks_by_status ON tasks(status)")
            else:
                self._harden_db_files()
        except BaseException:
            # Construction failed before the caller could register close().
            self.db.close()
            raise
        self.session = session
        self.next_id = next_id
        self._summary_cursor = 0
        self._unverified: set[int] = set()

    def _harden_db_files(self) -> None:
        """Probe sidecars on each write because journal mode can change after construction."""
        if self._db_path is None or os.name != "posix":
            return
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        uid = os.getuid()

        def needs_chmod(st: os.stat_result) -> bool:
            return stat.S_ISREG(st.st_mode) and st.st_uid == uid and stat.S_IMODE(st.st_mode) != 0o600

        for suffix in ("", "-wal", "-shm", "-journal"):
            candidate = self._db_path + suffix
            try:
                if not needs_chmod(os.lstat(candidate)):
                    continue
                fd = os.open(candidate, flags)
                try:
                    # The path may have changed since lstat. Only trust the opened file for chmod.
                    if needs_chmod(os.fstat(fd)):
                        os.fchmod(fd, 0o600)
                finally:
                    os.close(fd)
            except OSError:
                pass

    def close(self) -> None:
        self.db.close()

    def _row(self, r) -> Task:
        return Task(r[0], r[1], r[2])

    def add(self, title: str, activate: bool = False) -> Task:
        now = time.time()
        # The id first: if asking for it fails, nothing has changed yet, and the
        # active task stays active (public #1178 review: a failed id used to
        # leave the active task queued in an open transaction the next write
        # committed).
        new_id = self.next_id() if self.next_id else None  # None: AUTOINCREMENT
        status = "queued"
        with self.db:
            if activate or self.active() is None:
                self._deactivate()
                status = "active"
            cur = self.db.execute(
                "INSERT INTO tasks (id, title, status, created, updated) VALUES (?,?,?,?,?)",
                (new_id, title, status, now, now),
            )
            self._insert_history("task_add", title, cur.lastrowid)
        self._harden_db_files()
        return Task(cur.lastrowid, title, status)

    def _deactivate(self) -> None:
        self.db.execute("UPDATE tasks SET status='queued', updated=? WHERE status='active'", (time.time(),))

    def requeue_active(self) -> None:
        """Put the active task, if any, back in the queue."""
        with self.db:
            self._deactivate()

    def activate(self, task_id: int, *, revision: str | None = None) -> Task | None:
        if self.get(task_id) is None:
            return None
        with self.db:
            self._deactivate()
            self.db.execute(
                "UPDATE tasks SET status='active', title=COALESCE(?,title), updated=? WHERE id=?",
                (revision, time.time(), task_id),
            )
            self._insert_history("task_activate", "", task_id)
        self._harden_db_files()
        return self.get(task_id)

    def done(self, task_id: int) -> Task | None:
        if self.get(task_id) is None:
            return None
        with self.db:
            self.db.execute("UPDATE tasks SET status='done', updated=? WHERE id=?", (time.time(), task_id))
            self._insert_history("task_done", "", task_id)
        self._harden_db_files()
        return self.get(task_id)

    def finish_unverified(self, request: Task) -> None:
        """Park only the one-shot request created by this CLI invocation.

        An overlapping invocation can already have moved it back to the queue.
        Never withdraw a later activation, even one with the same title.
        """
        if not self.session or request.status != "active":
            return
        with self.db:
            changed = self.db.execute(
                """UPDATE tasks SET status='queued', updated=?
                   WHERE id=? AND title=? AND status IN ('active','queued')
                     AND (SELECT kind='task_add' AND session=?
                          FROM history WHERE task_id=tasks.id
                            AND kind IN ('task_add','task_activate','task_done','task_unverified')
                          ORDER BY id DESC LIMIT 1)""",
                (time.time(), request.id, request.title, self.session),
            )
            if changed.rowcount:
                self._insert_history("task_unverified", "", request.id)
                if self.db.execute("SELECT changes()").fetchone()[0] != 1:
                    raise sqlite3.IntegrityError("unverified task marker not saved")
        self._harden_db_files()

    def get(self, task_id: int) -> Task | None:
        r = self.db.execute("SELECT id, title, status FROM tasks WHERE id=?", (task_id,)).fetchone()
        return self._row(r) if r else None

    def active(self) -> Task | None:
        r = self.db.execute(
            "SELECT id, title, status FROM tasks WHERE status='active' ORDER BY updated DESC"
        ).fetchone()
        return self._row(r) if r else None

    def list(self, status: str | None = None) -> list[Task]:
        if status:
            rows = self.db.execute("SELECT id, title, status FROM tasks WHERE status=? ORDER BY id", (status,))
        else:
            rows = self.db.execute("SELECT id, title, status FROM tasks ORDER BY id")
        return [self._row(r) for r in rows]

    def for_observe(self, finished_kept: int) -> tuple[list[Task], int]:
        """Return open tasks and the highest finished IDs, in normal list order."""
        # OFFSET takes a signed 64-bit integer. A larger count keeps every task.
        limit = min(2**63 - 1, max(0, finished_kept))
        cutoff = self.db.execute(
            "SELECT id FROM tasks WHERE status='done' ORDER BY id DESC LIMIT 1 OFFSET ?", (limit,)
        ).fetchone()
        if cutoff is None:
            return self.list(), 0
        # The cutoff is the newest omitted finish. Include every task after it
        # and only active or queued tasks before it, using two indexed ranges.
        rows = self.db.execute(
            "SELECT id, title, status FROM tasks WHERE status IN ('active', 'queued') AND id<?"
            " UNION ALL SELECT id, title, status FROM tasks WHERE id>? ORDER BY id",
            (cutoff[0], cutoff[0]),
        )
        visible = [self._row(row) for row in rows]
        total = self.db.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
        return visible, total - len(visible)

    def recent(self, limit: int) -> list[Task]:
        """The last tasks, in the same order as list()."""
        rows = self.db.execute("SELECT id, title, status FROM tasks ORDER BY id DESC LIMIT ?", (limit,))
        return [self._row(r) for r in rows][::-1]

    def note_targets_since(self, note_id: int) -> list[tuple[int, int | None]]:
        """Notes are append-only. Return new note ids and their targets without loading the text."""
        return self.db.execute("SELECT id, task_id FROM notes WHERE id > ? ORDER BY id", (note_id,)).fetchall()

    def note(self, text: str, task_id: int | None = None) -> None:
        if task_id is None:
            a = self.active()
            task_id = a.id if a else None
        self.note_for(task_id, text)

    def note_for(self, task_id: int | None, text: str) -> None:
        """Save to the chosen task. An unassigned note stays unassigned."""
        self.db.execute("INSERT INTO notes (task_id, text, created) VALUES (?,?,?)", (task_id, text, time.time()))
        self.db.commit()
        self._harden_db_files()

    def notes(self, task_id: int | None = None, limit: int = 10) -> list[str]:
        if task_id is None:
            rows = self.db.execute("SELECT text FROM notes ORDER BY id DESC LIMIT ?", (limit,))
        else:
            rows = self.db.execute("SELECT text FROM notes WHERE task_id=? ORDER BY id DESC LIMIT ?", (task_id, limit))
        return [r[0] for r in rows][::-1]

    def log(self, kind: str, text: str, task_id: int | None = None) -> None:
        with self.db:
            self._insert_history(kind, text, task_id)
        self._harden_db_files()

    def _insert_history(self, kind: str, text: str, task_id: int | None) -> None:
        self.db.execute(
            "INSERT INTO history (task_id, session, kind, text, created) VALUES (?,?,?,?,?)",
            (task_id, self.session, kind, text, time.time()),
        )

    def summary(self) -> str:
        # Read the task list and its history boundary in a single snapshot. The
        # CLI shares the database across processes. Only fold new lifecycle
        # events into the local set instead of rereading history on every step.
        rows = self.db.execute(
            """SELECT id, title, status, (SELECT COALESCE(MAX(id), 0) FROM history)
               FROM tasks WHERE status!='done' ORDER BY id"""
        ).fetchall()
        if not rows:
            return "none"
        end = rows[0][3]
        hidden = self._unverified
        if end > self._summary_cursor:
            hidden = hidden.copy()
            for task_id, kind in self.db.execute(
                """SELECT task_id, kind FROM history WHERE id>? AND id<=?
                   AND kind IN ('task_unverified','task_activate') ORDER BY id""",
                (self._summary_cursor, end),
            ):
                if kind == "task_unverified":
                    hidden.add(task_id)
                else:
                    hidden.discard(task_id)
            if not self.db.in_transaction:
                self._unverified = hidden
                self._summary_cursor = end
        return (
            "\n".join(f"#{task_id} [{status}] {title}" for task_id, title, status, _ in rows if task_id not in hidden)
            or "none"
        )
