"""One displayed choice question. No dialogue history, audio, or confirmation tokens."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from time import monotonic

from ..stardive.context import PrimaryGoal

CHOICE_TTL_S = 120.0


def _normalized(label: str) -> str:
    return " ".join(label.split()).casefold().strip(" ，。！？,.!?…")


def _ordinal(text: str) -> int | None:
    if match := re.fullmatch(r"选?第?([一二三四五六七八九]|[0-9]{1,2})个?", text):
        number = match[1]
        return int(number) if number.isdecimal() else "一二三四五六七八九".index(number) + 1
    if match := re.fullmatch(r"(?:the )?(first|second|third|fourth)(?: one)?", text):
        return ("first", "second", "third", "fourth").index(match[1]) + 1
    return None


def option_ids(options: list[str]) -> tuple[int, ...]:
    # Process-local fingerprints let us reject stale replies without retaining
    # the old labels. A matching hash alone can never authorize continuation.
    return tuple(hash(_normalized(label)) for label in options)


def is_choice_reply(text: str, ids: tuple[int, ...]) -> bool:
    words = _normalized(text)
    return bool(ids) and (hash(words) in ids or _ordinal(words) is not None)


@dataclass(frozen=True)
class Clarification:
    turn: int
    scope: tuple = field(repr=False)
    choices: tuple[int, ...]
    readonly: bool
    sensitive: bool
    private: bool
    goal: PrimaryGoal | None = field(repr=False)
    issued_at: float = field(default_factory=monotonic)

    @staticmethod
    def ambiguous(text: str, options: list[str]) -> bool:
        words = _normalized(text)
        return sum(_normalized(label) in words for label in options) > 1

    def accepts(self, text: str, options: list[str], *, started_at: float | None, now: float) -> bool:
        if not 0 <= now - self.issued_at < CHOICE_TTL_S:
            return False
        if started_at is not None and not self.issued_at <= started_at <= now:
            return False
        if self.private or option_ids(options) != self.choices:
            return False
        labels = [_normalized(label) for label in options]
        if not all(labels) or len(set(labels)) != len(labels):
            return False
        # Literal labels and ordinals must agree. A longer instruction merely
        # mentioning a label belongs to another task.
        words = _normalized(text)
        ordinal = _ordinal(words)
        if ordinal is None:
            return words in labels
        return 1 <= ordinal <= len(labels) and (words not in labels or labels[ordinal - 1] == words)
