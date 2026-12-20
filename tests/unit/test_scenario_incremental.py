"""Verify the review chain after the initial one-writer replacement round."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
import scenario_revision as rev
from scenario_keywords import SPEC, load
from task_recall import lines, sha


@pytest.fixture(scope="module")
def snapshot():
    folder = SPEC / "review-04"
    private = folder / "combined/private"
    d = rev.verified(private / "decision.json", "35e3ce5945b08b357dda3fd94e4903c735afa48909b4ac3dfdb577dc364b28d9")
    return folder, d, rev.verified(*rev.pair(d["carry"]))


def test_delta_only_and_reason_replay(snapshot, tmp_path):
    folder, d, prev = snapshot
    lock = load(folder / "private/review-lock.json")
    plan = rev.verified(*rev.pair(lock["version"]))
    assert plan["previous"] == lock["previous"] == d["carry"]
    assert plan["replacements"] == {"gemini": lock["source"]}
    assert lock["source"][1] in rev.pair(lock["author_manifest"])[0].read_text("utf8")
    assert set(plan["delta"]) == set(lock["reviews"]) == {"gpt"}
    assert rev.verified(*rev.pair(d["audit"]))["new_reviews"] == lock["reviews"]
    previous = {tuple(e["key"]): e for e in rev.inventory(prev)["evidence"]}
    current = rev.inventory(d)["evidence"]
    kept = [e for e in current if e["key"][0] in prev["retained"]]
    delta = [e for e in current if e["key"][0] in prev["conflict_scenarios"]]
    assert len(kept) == prev["retained_pairs"] and len(kept) + len(delta) == 3000
    assert all(previous[tuple(e["key"])] == e for e in kept)
    assert [e["review"] for e in delta] == rev.read(lock["reviews"]["gpt"])
    assert len(delta) == plan["delta"]["gpt"]["count"]
    assert not {e["review"]["pair_token"] for e in previous.values()} & {
        e["review"]["pair_token"] for e in delta}
    replay = tmp_path / "decision.json"
    state = load(folder / "combined/private/state.json")
    rev.adjudicate(state, d["checks"], replay, carry=d["carry"])
    assert replay.read_bytes() == (folder / "combined/private/decision.json").read_bytes()


def test_next_assignment_matches_all_flags(snapshot):
    folder, d, prev = snapshot
    assert rev.verified(*rev.pair(d["carry"]))["retained"].items() <= d["retained"].items()
    jobs = list(rev.assignments(d, "gemini"))
    assert not list(rev.assignments(d, "gpt"))
    flags = {(sid, q, f) for sid, pairs in d["label_disputes"].items() for q, f in pairs}
    flags.update((sid, e["query_id"], e["fact_id"]) for sid, rows in d["reason_issues"].items() for e in rows)
    returned = rev.read(rev.named(folder / "combined/private/returns.jsonl"))
    assert {(s["scenario_id"], e["query_id"], e["fact_id"]) for s in returned for e in s["flags"]} == flags
    assert [s["scenario_id"] for s in jobs] == [s["scenario_id"] for s in returned] == d["conflict_scenarios"]
    assert len(jobs) + len(d["retained"]) == 200
    assert sum(s["facts"] * s["queries"] for s in jobs) == sum(s["pairs"] for s in returned) == 3000 - d["retained_pairs"]
    assert d["reviewed"] == prev["retained_pairs"] + sum(
        row["checked"] for ref in d["checks"] for row in rev.read(ref))
    work = SPEC / "rewrite-05/gemini"
    assert (work / "assignments.jsonl").read_bytes() == lines(jobs)
    assert sha(lines(jobs)) in (work / "START.md").read_text("utf8")
