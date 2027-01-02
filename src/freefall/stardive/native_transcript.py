"""Attribution of the final text used for an ordinary native voice input."""

from __future__ import annotations

from dataclasses import dataclass

from freefall.stardive.dsl import ActionCommand


@dataclass(slots=True)
class NativeInputTranscript:
    """One negotiated native read. Keep IDs and flags only, never a second copy of speech."""

    _item: str = ""
    _response: str = ""
    _response_done: bool = False
    _committed: bool = False
    _complete: bool = False
    _ambiguous: bool = False

    def observe(self, event: dict, prior_items: set[str]) -> None:
        """Use the reader's current events, including an in-budget final after response.done."""
        kind = event.get("type")
        if isinstance(kind, str) and kind.startswith("response."):
            # Once the reply is over, the reader may still receive a final
            # transcript. New output in that interval is a different reply.
            if self._response_done and kind in ("response.created", "response.text.delta"):
                self._ambiguous = True
            if kind == "response.done":
                self._response_done = True
            # Some peers omit response IDs. When present, they must agree.
            response = event.get("response")
            for rid in (event.get("response_id"), response.get("id") if isinstance(response, dict) else None):
                if rid is None:
                    continue
                if not isinstance(rid, str) or not rid.strip() or (self._response and rid != self._response):
                    self._ambiguous = True
                else:
                    self._response = rid
            return

        if kind in ("input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped"):
            if kind == "input_audio_buffer.speech_started" and (self._committed or self._complete):
                self._ambiguous = True
            if "item_id" not in event:
                return
        elif kind == "input_audio_buffer.committed":
            self._committed = True
        elif kind == "conversation.item.input_audio_transcription.completed":
            text = event.get("transcript")
            if self._complete or not isinstance(text, str) or not text.strip():
                self._ambiguous = True
            self._complete = True
        elif kind == "conversation.item.input_audio_transcription.failed":
            self._ambiguous = True
            return
        else:
            return
        item = event.get("item_id")
        if not isinstance(item, str) or not item.strip() or item in prior_items or (self._item and self._item != item):
            self._ambiguous = True
        else:
            self._item = item

    def needs_repetition(self, command: ActionCommand) -> bool:
        if self._committed and self._complete and not self._ambiguous:
            return False
        # The DSL compiles only non-nested batches. Never deliver a prefix
        # (e.g. focusing a different field) before reaching a blocked input.
        actions = command.args["actions"] if command.verb == "combo" else (command,)
        return any(action.verb in ("click", "type") for action in actions)
