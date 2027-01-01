"""One muted text question's screen evidence, from selection to delivery."""

from __future__ import annotations

import math
import re
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, TypedDict

from ..types import Frame

# Initializing stardive loads the realtime adapter, which imports this module.
# Keep its runtime helpers local to the methods that use them.
if TYPE_CHECKING:
    from ..stardive.context import TurnRecord
    from ..stardive.vision import ScaledFrame
    from .qwen_direct import QwenDirectLiveAgent, _TurnAuthority


class _ReplacementOptions(TypedDict):
    frame_ts: float
    seq: int
    tier: str
    budget_tokens: int
    max_bytes: int


class ViewUnavailable(Exception):
    """The current view can no longer support this answer. Never retry the request."""


def refers_to_current_screen(text: str) -> bool:
    """Narrow an already read-only request to the visible surface, excluding recall."""
    from ..stardive.intent import references_history, references_previous_answer

    return bool(
        re.search(r"屏幕|画面|页面|界面|当前窗口|这个窗口|这页|当前页|\b(?:screen|page|window)\b", text, re.I)
        and not references_history(text)
        and not references_previous_answer(text)
        and not re.search(r"刚才|之前|上一页|上一个|\b(?:previous|earlier|last)\b", text, re.I)
    )


class ReadonlyView:
    """Never retained by a session, an adapter or a saved turn."""

    def __init__(self, agent: QwenDirectLiveAgent, authority: _TurnAuthority):
        self.agent = agent
        self.authority = deepcopy(authority)
        self.target = self._target()
        self.adapter = agent.adapter
        self.turn = agent._active_turn
        self.job = agent.s.job
        self.goal = agent.context.primary_goal
        self.source: Frame
        self.record: TurnRecord | None = None
        self.reprepared = False
        self.sent = False
        self.track: list[tuple[Frame, int, int, int | None]] = []

    def _target(self):
        a = self.agent
        s = a.s
        return (
            a._current_page_key(),
            s.state.get("frontmost_bundle"),
            a._ax_focus_signature(),
            a._interrupt_seq,
            a.stats["takeovers"],
            a.context.revoke_generation,
            s._observe_epoch,
            s.voice_session_id,
            s.current,
            s.capture_mode,
            getattr(s, "readonly_mode", False),
            s.confirmations,
        )

    def owns_request(self) -> bool:
        a = self.agent
        return (
            not a.s._closed
            and a.s._qwen_text_agent is a
            and a.s.live is None
            and a.adapter is self.adapter
            and a.s.job is self.job
            and a._active_turn is self.turn
            and a.context.primary_goal is self.goal
            and (self.record is None or a.context.step_count == self.record.step_id)
        )

    def select(self, source: Frame, *, budget: int, can_refresh: bool) -> None:
        # Metadata can arrive in place while the original JPEG is being scaled.
        if self.sent:
            self.check()
        self.source = self.checked = source
        self.snapshot = replace(source, meta=deepcopy(source.meta))
        self.budget = budget
        self.can_refresh = can_refresh

    def check_authority(self) -> None:
        from ..stardive.vision import same_surface_geometry

        a = self.agent
        s = a.s
        if (
            a._turn_block_reason(self.authority)
            or a._memory_revoked
            or not self.owns_request()
            or s.owner is not True
            or s.capture_mode != "screen"
            or s._pending_confirms
            or a._effective_pending_confirm() is not None
            or self._target() != self.target
            or not s._frame_ready(self.source, s._fresh_cutoff)
            or not same_surface_geometry(self.snapshot, self.source)
            or self.source.meta.get("crop_region") is not None
        ):
            raise ViewUnavailable

    def _changed(self, before: Frame, after: Frame, now: float) -> bool:
        from ..stardive.vision import TILE_GRID_COLS, TILE_GRID_ROWS, frame_diff_tiles

        # Lossless interior edits (e.g. a single digit) can round to zero in a tile average.
        tiles, overflow = frame_diff_tiles(after)
        if overflow or (
            tiles
            and any(TILE_GRID_COLS <= idx < TILE_GRID_COLS * (TILE_GRID_ROWS - 1) for idx, *_ in tiles)
            and self.agent.pixel_diff.meaningful_change([after], now=now)
        ):
            return True
        if before.jpeg == after.jpeg:
            return False
        # A zero rounded fraction alone cannot overrule changed image bytes.
        if after.meta.get("tile_rgb_diff_ratio") == 0 and not tiles:
            return any(self.agent.diff_detector.post_click_change(before.jpeg, after.jpeg))
        return any(self.agent.diff_detector.post_click_change(before, after))

    def check(self, *, allow_refresh: bool = False) -> Frame | None:
        from ..server.dispatch import _approval_mismatch
        from ..stardive.action_barrier import _valid_nonneg_client_ts

        self.check_authority()
        a = self.agent
        s = a.s
        latest = s.ring.newest()
        now = s.clock.now()
        if (
            latest is None
            or max(s._pending_meta_frames, default=-1) > latest.seq
            or not math.isfinite(latest.t)
            or latest.t > now
            or not s._frame_ready(latest, s._fresh_cutoff)
            or _approval_mismatch(self.source, latest, now) not in (None, "pixels")
        ):
            raise ViewUnavailable
        if latest is self.checked:
            return None

        # A transient intervening change matters even if the last JPEG matches.
        # Do not infer intervening views after an eviction or capture restart.
        frames = s.ring.latest(latest.seq - self.checked.seq + 1)
        if not frames or frames[0] is not self.checked or frames[-1] is not latest:
            raise ViewUnavailable
        anchor = self.source
        for prev, frame in zip(frames, frames[1:]):
            captured = _valid_nonneg_client_ts(frame.meta.get("captured", frame.meta.get("client_ts")))
            previous = _valid_nonneg_client_ts(prev.meta.get("captured", prev.meta.get("client_ts")))
            if (
                not s._frame_ready(frame, s._fresh_cutoff)
                or _approval_mismatch(anchor, frame, now) not in (None, "pixels")
                or frame.t < prev.t
                or captured is None
                or previous is None
                or captured < previous
                or not frame.meta.get("meta_received")
                or not anchor.meta.get("meta_received")
                or frame.meta["display"] != s.display
                or frame.meta.get("crop_region") is not None
            ):
                raise ViewUnavailable
            if self._changed(anchor, frame, now):
                if (
                    not allow_refresh
                    or captured <= previous
                    or self.sent
                    or not self.can_refresh
                    or self.reprepared
                    or anchor is not self.source
                    or s.display not in s.displays
                    or len(s.displays) != 1
                    or not (s.state.get("frontmost_bundle") or s.state.get("frontmost_app"))
                    or not any(a._ax_focus_signature()[1:])
                ):
                    raise ViewUnavailable
                anchor = frame
        self.checked = latest
        return latest if anchor is not self.source else None

    async def prepare(self, text: str) -> tuple[ScaledFrame, str]:
        """Called immediately before the first question or image, after setup and any silence."""
        replacement = self.check(allow_refresh=True)
        rec = self.record
        if rec is None or rec.frame is None or rec.frame.seq != self.source.seq:
            raise ViewUnavailable
        if replacement is not None:
            from ..stardive.vision import REALTIME_MAX_IMAGE_BYTES, passthrough_jpeg, scale_frame

            self.reprepared = True
            self.source = replacement
            opts: _ReplacementOptions = dict(
                frame_ts=replacement.t,
                seq=replacement.seq,
                tier="cruise",
                budget_tokens=self.budget,
                max_bytes=REALTIME_MAX_IMAGE_BYTES,
            )
            scaled = passthrough_jpeg(replacement.jpeg, replacement.width, replacement.height, **opts)
            if scaled is None:
                scaled = await self.agent._run_vision(scale_frame, replacement.jpeg, cursor_norm=None, **opts)
            self.check()
            # Only edit the generated step header, never timestamps in user text.
            before = rec.user_text
            first_line, separator, body = before.partition("\n")
            first_line = first_line.replace(f"seq={rec.frame.seq} ", f"seq={scaled.seq} ", 1)
            first_line = first_line.replace(f" t={rec.ts:.3f}s tier=", f" t={scaled.frame_ts:.3f}s tier=", 1)
            rec.user_text = first_line + separator + body
            text = text.replace(before, rec.user_text, 1)
            rec.frame = scaled
            rec.ts = scaled.frame_ts
        self.sent = True
        if not self.track:
            self.track = self.agent._begin_frame_upload(self.source)
        return rec.frame, text
