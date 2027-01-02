"""Replay anonymous ordinary native turns against the input transcript check. See the adjacent guide."""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Iterable

from freefall.stardive.dsl import ActionCommand
from freefall.stardive.native_transcript import NativeInputTranscript

# Closed vocabulary only. Input contains relationships, never the underlying
# identifiers, text, audio, screen, coordinates or command payloads.
_FIELDS = {
    "label": ("ordinary", "restricted", "unknown"),
    "asr": ("on", "off", "rejected"),
    "command": ("click", "type", "combo"),
    "preview": ("none", "partial", "full"),
    "commit": ("current", "no_id", "reused", "absent"),
    "final": ("current", "no_id", "other_item", "blank", "failed", "missing", "late"),
    "response": ("matched", "omitted", "conflict"),
    "onset": ("single", "repeated"),
}


def _would_repeat(row: dict[str, str]) -> bool:
    evidence = NativeInputTranscript()

    def event(kind: str, **fields: str) -> None:
        evidence.observe({"type": kind, **fields}, {"previous"})

    if row["commit"] != "absent":
        item = {"current": "one", "no_id": "", "reused": "previous"}[row["commit"]]
        event("input_audio_buffer.committed", item_id=item)
    if row["onset"] == "repeated":
        event("input_audio_buffer.speech_started")
    if row["response"] != "omitted":
        event("response.created", response_id="a")
        event("response.text.delta", response_id="b" if row["response"] == "conflict" else "a")
    event("response.done")
    # Only events available to the reader by its deadline count. A final
    # with a different nonempty ID was filtered out by the reader as stale.
    final = row["final"]
    prefix = "conversation.item.input_audio_transcription."
    if final == "failed":
        event(prefix + "failed")
    if final in ("current", "no_id", "blank"):
        event(
            prefix + "completed", item_id="" if final == "no_id" else "one", transcript="" if final == "blank" else "_"
        )
    cmd = ActionCommand(row["command"])
    if cmd.verb == "combo":
        cmd = ActionCommand("combo", {"actions": [ActionCommand("key"), ActionCommand("click")]})
    return evidence.needs_repetition(cmd)


def summarize(lines: Iterable[str]) -> dict:
    """Count one first eligible command per turn. Off and rejected ASR are out of scope."""
    totals: Counter[str] = Counter()
    observed: Counter[str] = Counter()
    repeated: Counter[str] = Counter()
    for n, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
            if (
                not isinstance(row, dict)
                or row.keys() != _FIELDS.keys()
                or any(row[key] not in allowed for key, allowed in _FIELDS.items())
            ):
                raise ValueError
        except (ValueError, RecursionError):
            raise ValueError(f"Expected an anonymous turn at line {n}") from None
        totals["rows"] += 1
        if row["asr"] != "on":
            totals[row["asr"]] += 1
            continue
        totals["enabled"] += 1
        repeat = _would_repeat(row)
        totals["would_repeat"] += int(repeat)
        for key, value in row.items():
            if key != "asr":
                observed[f"{key}.{value}"] += 1
                repeated[f"{key}.{value}"] += int(repeat)
    normal = observed["label.ordinary"]
    return {
        "totals": dict(totals),
        "ordinary_repeat_fraction": repeated["label.ordinary"] / normal if normal else None,
        "by_attribute": {key: {"observed": count, "would_repeat": repeated[key]} for key, count in observed.items()},
    }


if __name__ == "__main__":
    try:
        print(json.dumps(summarize(sys.stdin), sort_keys=True))
    except ValueError as error:
        raise SystemExit(str(error)) from None
