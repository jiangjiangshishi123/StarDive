"""Offline replay uses categorical observations only."""

import json
import runpy
from pathlib import Path

import pytest

summarize = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "bench_native_transcript.py"))["summarize"]


def sample(**fields):
    row = {
        "label": "ordinary",
        "asr": "on",
        "command": "click",
        "preview": "none",
        "commit": "current",
        "final": "current",
        "response": "matched",
        "onset": "single",
    }
    return json.dumps(row | fields)


@pytest.mark.parametrize(
    "values",
    [
        {"commit": "no_id"},
        {"commit": "reused"},
        {"commit": "absent"},
        {"final": "no_id"},
        {"final": "other_item"},
        {"final": "blank"},
        {"final": "failed"},
        {"final": "missing", "preview": "full"},
        {"final": "late", "preview": "partial"},
        {"onset": "repeated"},
        {"response": "conflict"},
    ],
)
def test_observation_uses_the_current_voice_policy(values):
    rows = [sample(command=verb, **values) for verb in ("click", "type", "combo")]
    report = summarize(rows)
    assert report["ordinary_repeat_fraction"] == 1.0
    for key, value in values.items():
        assert report["by_attribute"][f"{key}.{value}"] == {"observed": 3, "would_repeat": 3}


def test_response_id_omission_is_not_a_mismatch_and_unlabeled_turns_are_not_false_positives():
    report = summarize(
        [
            sample(response="omitted"),
            sample(final="late"),
            sample(asr="off"),
            sample(asr="rejected"),
            sample(label="restricted", final="missing"),
            sample(label="unknown", final="missing"),
        ]
    )
    assert report["ordinary_repeat_fraction"] == 0.5
    assert report["totals"] == {"rows": 6, "enabled": 4, "off": 1, "rejected": 1, "would_repeat": 3}
    assert summarize([sample(label="unknown")])["ordinary_repeat_fraction"] is None


@pytest.mark.parametrize("bad", ["{", "null", sample(item_id="untrusted"), sample(final="untrusted")])
def test_invalid_input_stops_without_echoing_payload(bad):
    with pytest.raises(ValueError, match="^Expected an anonymous turn at line 2$"):
        summarize([sample(), bad])
