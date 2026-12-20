"""One-writer incremental review. Only the synthetic scenario training archive is used."""
from collections import Counter
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
import scenario_revision as rev
import scenario_seal as seal
from scenario_keywords import SPEC, load
from task_recall import lines, sha

ROUND = SPEC / "review-03"
COMBINED = ROUND / "combined"
PRIVATE = COMBINED / "private"
LOCK = ROUND / "private/review-lock.json"
DECISION = PRIVATE / "decision.json"


def test_annotation_preserves_author_judgment_and_model_input():
    lock = rev.verified(LOCK, "3df51763a632d6b48538b3eb16ed7f4c7969d0df7b5c3eff39991f68e7c4bcee")
    note = rev.verified(*rev.pair(lock["annotation"]))
    assert note["source"] == lock["source"]
    assert note["source"][1] in rev.pair(note["writer_manifest"])[0].read_text("utf8")
    raw, derived = rev.read(note["source"]), rev.read(note["derived"])
    for rows in (raw, derived):
        fields = [(k, q, doc, p["label"]) for k, q, doc, p in rev.sd.matrix(rows)]
        assert len(fields) == 423 and sha(lines(fields)) == note["training_fields_sha256"]
    assert rev.sd.validate(derived, "sealed", "gemini")["pairs"] == 423
    for key, query, _, p in rev.sd.matrix(derived):
        if "/".join((*key, "reason")) == note["field"]:
            assert note["scope_quote"] in query and note["scope_quote"] in p["reason"]
            assert p["reason"] == note["annotated"] and p["reason"].endswith(note["original"])
            p["reason"] = note["original"]
    assert derived == raw


def test_single_review_keeps_every_original_receipt():
    lock = load(LOCK)
    plan = rev.verified(*rev.pair(lock["version"]))
    previous = rev.verified(*rev.pair(plan["previous"]))
    state = load(PRIVATE / "state.json")
    assert set(plan["replacements"]) == {"gemini"} and set(plan["delta"]) == {"gpt"}
    assert load(rev.pair(state["audit"])[0])["new_reviews"] == lock["reviews"]
    assert state["authors"]["gpt"][1] == previous["authors"]["gpt"][1]
    assert state["reviews"]["gemini"][1] == previous["reviews"]["gemini"][1]
    old = {tuple(x["key"]): x for x in rev.inventory(previous)["evidence"]}
    rows = rev.inventory(state)["evidence"]
    kept = [x for x in rows if x["key"][0] in previous["retained"]]
    assert len(kept) == 2577 and all(x == old[tuple(x["key"])] for x in kept)
    delta = [x for x in rows if x["key"][0] in previous["conflict_scenarios"]]
    assert len(delta) == 423 and all(x["reviewer"] == "gpt" for x in delta)
    assert [x["review"] for x in delta] == rev.read(lock["reviews"]["gpt"])
    assert Counter((x["original"]["label"], x["review"]["label"]) for x in delta) == {
        ("NO", "NO"): 285, ("YES", "YES"): 131, ("NO", "UNCERTAIN"): 3, ("YES", "UNCERTAIN"): 4,
    }


def test_decision_replay_and_rejected_seal(tmp_path):
    state = load(PRIVATE / "state.json")
    decision = rev.verified(DECISION, "097560158bffb73fae96f1a8a3cae7cfd70462a4ded0799b8a6e2425e874ebe5")
    out = tmp_path / "decision.json"
    rev.adjudicate(state, decision["checks"], out, carry=decision["carry"])
    assert out.read_bytes() == DECISION.read_bytes()
    assert len(decision["retained"]) == 190 and decision["retained_pairs"] == 2832
    assert len(decision["label_disputes"]) == len(decision["reason_issues"]) == 5
    jobs = list(rev.assignments(decision, "gemini"))
    assert not list(rev.assignments(decision, "gpt"))
    assert lines(jobs) == (SPEC / "rewrite-04/gemini/assignments.jsonl").read_bytes()
    returns = rev.read(rev.named(PRIVATE / "returns.jsonl"))
    assert [x["scenario_id"] for x in returns] == [x["scenario_id"] for x in jobs]
    assert sum(len(x["flags"]) for x in returns) == 13
    assert sum(x["pairs"] for x in returns) == sum(x["facts"] * x["queries"] for x in jobs) == 168
    with pytest.raises(ValueError, match="unresolved scene"):
        seal.seal({a: rev.pair(state["authors"][a]) for a in rev.sd.WRITERS},
                  {a: rev.pair(state["reviews"][a]) for a in rev.sd.WRITERS},
                  COMBINED, state["audit"][1], *rev.pair(load(LOCK)["isolation"]),
                  DECISION, rev.file_sha(DECISION), None, None, tmp_path / "sealed")
    assert not (tmp_path / "sealed").exists()
