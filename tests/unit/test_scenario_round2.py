"""Replay the archived second cross-review using only synthetic training material."""
from collections import Counter
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
import scenario_revision as rev
from scenario_keywords import SPEC, load
from task_recall import lines, sha

ROUND = SPEC / "review-02"
PRIVATE = ROUND / "combined/private"
DECISION = PRIVATE / "decision.json"
NEXT = SPEC / "rewrite-03/gemini/assignments.jsonl"


def test_two_receipts_and_unchanged_rows():
    lock = rev.verified(ROUND / "private/review-lock.json",
                        "4e431217492de958c0f93876bb820ce606910fdc941164681d97030001146564")
    state = load(PRIVATE / "state.json")
    audit = rev.verified(*rev.pair(state["audit"]))
    assert audit["new_reviews"] == lock["reviews"]
    assert rev.verified(*rev.pair(lock["receipt"]))["sha256"] == lock["reviews"]["gemini"][1]
    assert lock["model"]["gemini"] in rev.pair(lock["external_manifest"])[0].read_text("utf8")
    previous = rev.verified(*rev.pair(load(DECISION)["carry"]))
    old = {tuple(e["key"]): e for e in rev.inventory(previous)["evidence"]}
    current = {tuple(e["key"]): e for e in rev.inventory(state)["evidence"]}
    assert len(current) == 3000
    kept = {key: value for key, value in old.items() if key[0] in previous["retained"]}
    assert len(kept) == 1980 and all(current[k] == v for k, v in kept.items())
    replaced = [e for k, e in current.items() if k not in kept]
    for reviewer, n in (("gemini", 238), ("gpt", 782)):
        rows = [e["review"] for e in replaced if e["reviewer"] == reviewer]
        assert len(rows) == n and rows == rev.read(lock["reviews"][reviewer])
    assert Counter((e["original"]["label"], e["review"]["label"]) for e in replaced) == {
        ("YES", "YES"): 299, ("NO", "NO"): 686, ("YES", "NO"): 2, ("NO", "YES"): 5,
        ("YES", "UNCERTAIN"): 26, ("NO", "UNCERTAIN"): 2,
    }


def test_reason_audit_inputs_and_decision(tmp_path):
    state = load(PRIVATE / "state.json")
    d = rev.verified(DECISION, "41df958a4d68b6ae3c42d5e5ecdd663183e4ec4fd4ad7457f5056409d7a7ad5a")
    manuscript = {r["scenario_id"]: r for ref in state["authors"].values() for r in rev.read(ref)}
    ev = {tuple(e["key"]): e for e in rev.inventory(state)["evidence"]}
    audited = set()
    for i, ref in enumerate(d["checks"]):
        inputs = (PRIVATE / f"reasons-{i}.jsonl").read_text("utf8").splitlines()
        checks = {row["scenario_id"]: row["checked"] for row in rev.read(ref)}
        for line in inputs:
            sid, docs, questions, pairs = json.loads(line)
            assert docs == rev.sd.documents(manuscript[sid])
            assert questions == {q["query_id"]: q["text"] for q in manuscript[sid]["queries"]}
            assert len(pairs) == checks.pop(sid) == len(docs) * len(questions)
            for q, f, label, a, b in pairs:
                key = sid, q, f
                e = ev[key]
                assert key not in audited
                audited.add(key)
                assert label == e["original"]["label"] == e["review"]["label"]
                assert (a, b) == (e["original"]["reason"], e["review"]["reason"])
        assert not checks
    assert len(audited) == 669
    replay = tmp_path / "decision.json"
    rev.adjudicate(state, d["checks"], replay, d["carry"])
    assert replay.read_bytes() == DECISION.read_bytes()
    assert d["reviewed"] == 1980 + 669
    assert len(d["retained"]) == 172 and d["retained_pairs"] == 2577
    assert len(d["label_disputes"]) == 23 and len(d["reason_issues"]) == 5
    with pytest.raises(ValueError, match="incomplete reason review"):
        rev.adjudicate(state, d["checks"][:-1], tmp_path / "partial.json", d["carry"])


def test_whole_scene_returns_and_one_writer_only(tmp_path):
    d = load(DECISION)
    returns = rev.read(rev.named(PRIVATE / "returns.jsonl"))
    assert [r["scenario_id"] for r in returns] == d["conflict_scenarios"]
    assert all(r["action"] == "replace_whole_scene" for r in returns)
    assert sum(r["pairs"] for r in returns) == 423
    flagged = {(r["scenario_id"], f["query_id"], f["fact_id"]) for r in returns for f in r["flags"]}
    disputes = {(s, q, f) for s, cells in d["label_disputes"].items() for q, f in cells}
    reasons = {(s, x["query_id"], x["fact_id"]) for s, cells in d["reason_issues"].items() for x in cells}
    assert flagged == disputes | reasons and len(flagged) == 42
    assert not list(rev.assignments(d, "gpt"))
    jobs = list(rev.assignments(d, "gemini"))
    assert lines(jobs) == NEXT.read_bytes()
    assert len(jobs) == 28 and sum(r["facts"] * r["queries"] for r in jobs) == 423
    assert all(set(r) == {"scenario_id", "facts", "queries", "fact_languages", "query_languages",
                          "suggested_multi"} for r in jobs)
    assert sha(lines(jobs)) in NEXT.with_name("START.md").read_text("utf8")
    with pytest.raises(ValueError, match="wrong replacements"):
        rev.prepare(rev.named(DECISION), {}, tmp_path / "incomplete", 2)
    assert not (tmp_path / "incomplete").exists()
