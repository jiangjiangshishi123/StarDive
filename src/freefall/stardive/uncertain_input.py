# @contract: docs/design/client-contract.md (§2.2) & protocol/client-contract/uncertain_input_cases.json
"""Session-only protection for an ordinary Live input whose receipt never arrived."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from freefall.commands import Command
    from freefall.server.dispatch import LiveStep
    from freefall.server.session import Session


VERIFY_INPUT = "上一步没有收到回执，可能已经生效。请先核对结果，再告诉我下一步要做什么。"
_PREVIOUS_TASK = re.compile(r"(?:请|好的?[,，\s]*)?(?:接着|继续)(?:做|执行)?(?:上一项|上一步|刚才的任务)[。！!.,\s]*")


def is_short_resume(text: str) -> bool:
    from freefall.stardive.context import is_checkpoint_resume_phrase

    cleaned = text.strip()
    return is_checkpoint_resume_phrase(cleaned) or (
        len(cleaned) <= 32 and _PREVIOUS_TASK.fullmatch(cleaned) is not None
    )


@dataclass(frozen=True, slots=True)
class _Origin:
    generation: int
    voice_session: str
    owner: int
    mode: str
    display: int
    frame_generation: int
    task_id: int | None
    matter: str | None


class UncertainInput:
    """Capture ownership before awaiting dispatch. A superseded sender cannot arm a new turn."""

    def __init__(self) -> None:
        self._generation = 0
        self._pending: _Origin | None = None

    def reset(self) -> None:
        self._generation += 1
        self._pending = None

    def origin(self, s: Session) -> _Origin | None:
        if not s.owner or s.stopping or s._closed or s.frames_held is not None:
            return None
        return _Origin(
            self._generation,
            s.voice_session_id,
            id(s.owner_proof),  # object identity only, never the credential
            s.mode,
            s.display,
            s._frame_generation,
            s.current,
            getattr(s.coordinator, "current_matter_id", None),
        )

    def record(self, s: Session, origin: _Origin | None, cmd: Command, step: LiveStep) -> None:
        if (
            origin is not None
            and step.sent
            and step.error == "no_ack"
            and step.acknowledged_at is None
            and not step.not_executed
            and not step.pre_press_veto
            and step.confirm_token is None
            and (
                cmd.verb == "type"
                or (cmd.verb == "click" and cmd.args.get("button") == "left" and cmd.args.get("count") == 1)
            )
            and origin == self.origin(s)
        ):
            self._pending = origin

    def pending(self, s: Session) -> bool:
        return self._pending is not None and self._pending == self.origin(s)
