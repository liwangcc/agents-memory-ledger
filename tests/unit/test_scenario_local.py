"""Local B2 profile and reassigned anonymous packet. No external reviewer output required."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
import scenario_4060 as local
import scenario_pipeline as flow
from scenario_revision import read, verified


def test_reassigned_packet_is_identical_and_anonymous():
    a = verified(flow.SPEC / "review-02/private/opus-assignment.json",
                 "4f99c9cbd9eca8b2a09c31bc29040de82dc2e0224cbe0be4555b713697d10c77")
    assert a["assigned_reviewer"] == "Opus 5.5" and a["assignment_only"]
    assert a["review_packet"][1] == a["source_packet"][1]
    packet = read(a["review_packet"])
    assert packet == read(a["source_packet"])
    assert len(packet) == len({r["pair_token"] for r in packet}) == 238
    assert all(set(r) == {"pair_token", "query", "document"} for r in packet)
