"""Bind revision reads to one published file, without looking for it elsewhere."""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Callable
from pathlib import Path


def _identity(info: os.stat_result) -> tuple[int, int, int] | None:
    # A recycled inode alone cannot distinguish a replacement. Creation time
    # is unavailable on some filesystems. Never substitute mtime or POSIX ctime.
    born = getattr(info, "st_birthtime_ns", 0) or int((getattr(info, "st_birthtime", 0) or 0) * 1e9)
    if not born and not hasattr(info, "st_birthtime") and hasattr(info, "st_file_attributes"):
        # Python 3.11 on Windows exposes creation time as st_ctime_ns.
        born = info.st_ctime_ns
    if not info.st_dev or not info.st_ino or born <= 0:
        return None
    if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        return None
    return info.st_dev, info.st_ino, born


def delivery_identity(path: Path, *, opened: os.stat_result | None = None) -> str:
    """Return an opaque binding or an empty string if the file cannot be identified."""
    if not path.is_absolute() or ".." in path.parts:
        return ""
    try:
        parents = []
        for parent in reversed(path.parents):
            info = parent.lstat()
            key = _identity(info)
            if not key or not stat.S_ISDIR(info.st_mode):
                return ""
            parents.append(key)
        info = path.lstat()
        key = _identity(info)
        if not key or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            return ""
        if opened is not None and (
            not stat.S_ISREG(opened.st_mode) or _identity(opened) != key or opened.st_nlink != 1
        ):
            return ""
    except (OSError, ValueError, OverflowError):
        return ""
    return hashlib.sha256(os.fsencode(path) + repr((parents, key)).encode("ascii")).hexdigest()


def read_delivery(path: Path, identity: str, *, max_bytes: int, enabled: Callable[[], bool]) -> bytes | None:
    """Read bounded bytes once from a checked descriptor. Never reopen by filename for parsing."""
    if not identity or not enabled() or delivery_identity(path) != identity:
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        with os.fdopen(os.open(path, flags), "rb") as stream:
            start = os.fstat(stream.fileno())
            if not 0 < start.st_size <= max_bytes or delivery_identity(path, opened=start) != identity or not enabled():
                return None
            data = stream.read(start.st_size + 1)
            end = os.fstat(stream.fileno())
            if len(data) != start.st_size or end.st_size != start.st_size:
                return None
            if start.st_mtime_ns != end.st_mtime_ns or start.st_ctime_ns != end.st_ctime_ns:
                return None
            if not enabled() or delivery_identity(path, opened=end) != identity:
                return None
            return data
    except (OSError, ValueError):
        return None
