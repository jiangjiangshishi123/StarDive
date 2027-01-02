"""Attribution of the final text used for an ordinary native voice input."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from freefall.stardive.dsl import ActionCommand


@dataclass(slots=True, repr=False)
class NativeInputTranscript:
    """One negotiated native read. Keep IDs and flags only, never a second copy of speech."""

    _item: str = ""
    _response: str = ""
    _response_done: bool = False
    _committed: bool = False
    _complete: bool = False
    _issues: set[str] = field(default_factory=set)
    _sampled: bool = False
    preview: bool = False
    in_tail: bool = False
    tail_expired: bool = False
    ignored_other_item: bool = False
    prior_restriction: bool = False

    def observe(self, event: dict, prior_items: set[str]) -> None:
        """Use the reader's current events, including an in-budget final after response.done."""
        kind = event.get("type")
        if isinstance(kind, str) and kind.startswith("response."):
            # Once the reply is over, the reader may still receive a final
            # transcript. New output in that interval is a different reply.
            if self._response_done and kind in ("response.created", "response.text.delta"):
                self._issues.add("response_conflict")
            if kind == "response.done":
                self._response_done = True
            # Some peers omit response IDs. When present, they must agree.
            response = event.get("response")
            for rid in (event.get("response_id"), response.get("id") if isinstance(response, dict) else None):
                if rid is None:
                    continue
                if not isinstance(rid, str) or not rid.strip() or (self._response and rid != self._response):
                    self._issues.add("response_conflict")
                else:
                    self._response = rid
            return

        if kind in ("input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped"):
            if kind == "input_audio_buffer.speech_started" and (self._committed or self._complete):
                self._issues.add("repeated_onset")
            if "item_id" not in event:
                return
        elif kind == "input_audio_buffer.committed":
            self._committed = True
        elif kind == "conversation.item.input_audio_transcription.delta":
            self.preview = True
            return
        elif kind == "conversation.item.input_audio_transcription.completed":
            self.in_tail = self._response_done
            text = event.get("transcript")
            if self._complete or not isinstance(text, str) or not text.strip():
                self._issues.add("invalid_final")
            self._complete = True
        elif kind == "conversation.item.input_audio_transcription.failed":
            self._issues.add("failed")
            return
        else:
            return
        item = event.get("item_id")
        if not isinstance(item, str) or not item.strip():
            self._issues.add("missing_item_id")
        elif item in prior_items or (self._item and self._item != item):
            self._issues.add("item_conflict")
        else:
            self._item = item

    @staticmethod
    def applies(command: ActionCommand) -> bool:
        actions = command.args["actions"] if command.verb == "combo" else (command,)
        return any(action.verb in ("click", "type") for action in actions)

    def needs_repetition(self, command: ActionCommand) -> bool:
        """Counterfactual check, never a grant of authority to act."""
        return self.applies(command) and bool(
            self._issues or self.prior_restriction or not self._committed or not self._complete
        )

    def should_ask(self, command: ActionCommand, *, restricted: bool, counts: Counter[str]) -> bool:
        """Observe the first eligible command once, but check restrictions again on each action."""
        if not self.applies(command):
            return False
        would_repeat = self.needs_repetition(command)
        restricted = restricted or self.prior_restriction
        if not self._sampled:
            self._sampled = True
            if restricted:
                counts["restricted"] += 1
            else:
                counts["ordinary"] += 1
                counts["would_repeat"] += int(would_repeat)
                counts.update(self._issues)
                if not self._committed:
                    counts["missing_commit"] += 1
                if not self._complete:
                    counts["no_final"] += 1
                if not self._response:
                    counts["no_response_id"] += 1
                if self.preview:
                    counts["preview"] += 1
                if self.in_tail:
                    counts["final_in_tail"] += 1
                if self.tail_expired:
                    counts["tail_expired"] += 1
                if self.ignored_other_item:
                    counts["filtered_item"] += 1
        return restricted and would_repeat
