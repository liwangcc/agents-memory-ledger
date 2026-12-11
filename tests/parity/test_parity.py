"""The standalone engine gives the transcript Hermes gave for the same synthetic session (hermes_baseline.py)."""
import json
from pathlib import Path

import pytest

import scenario
from agents_memory_ledger import config as settings
from agents_memory_ledger.core import Memory

GOLDEN = Path(__file__).with_name("hermes_transcript.json")


def test_same_transcript_as_under_hermes(tmp_path):
    if not GOLDEN.is_file():
        pytest.skip("record it first: hermes_baseline.py ... --write")
    data = tmp_path / "data"  # with the settings the service constructs the engine with
    memory = Memory(data, settings.engine_settings(settings.load(data, {})))
    try:
        played = scenario.run(memory.provider)
    finally:
        memory.close()
    recorded = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert len(played) == len(recorded)

    def asked(step: dict) -> dict:
        """The step without the words of an approval: those are this package's own since 2026-12-01
        (engine/semantic/approval_text.py); whether it asks, and how, is still Hermes'."""
        directive = step.get("directive")
        return {**step, "directive": {k: v for k, v in directive.items() if k != "message"}} if directive else step

    for step, (ours, theirs) in enumerate(zip(played, recorded)):
        if ours.get("call", {}).get("action") == "forget" and "hint" in theirs.get("answer", {}):
            # Standalone deletion dropped the legacy Hermes-only USER.md/MEMORY.md instructions.
            assert ours["answer"]["hint"] == theirs["answer"]["hint"].split(" If a memory entry")[0]
            theirs = {**theirs, "answer": {**theirs["answer"], "hint": ours["answer"].get("hint")}}
        assert asked(ours) == asked(theirs), f"step {step}"
