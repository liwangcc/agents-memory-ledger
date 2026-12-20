"""Cross-review retention, real archived fixtures and B2 guards. No acceptance questions."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "benchmarks")]
import scenario_features as features
import scenario_pipeline as pipe
import scenario_revision as rev
import scenario_gate_b2 as gate
from scenario_keywords import SPEC, load
from task_recall import lines, sha

PRIV = SPEC / "review-01/private"
DECISION = PRIV / "decision.json"
PATCH = SPEC / "rewrite-02/gpt/replacements.jsonl"


def test_receipt_provenance_and_counts(tmp_path):
    result = load(DECISION)
    state = load(PRIV / "state.json")
    evidence = rev.inventory(state)["evidence"]
    assert len(evidence) == 3000 and sha(lines(evidence)) == result["evidence_sha256"]
    assert len(result["label_disputes"]) == 38 and len(result["reason_issues"]) == 27
    assert len(result["retained"]) == 135 and result["retained_pairs"] == 1980
    assert result["reviewed"] == 2395
    assert sum(len(v) for v in result["label_disputes"].values()) == 53
    assert sum(len(v) for v in result["reason_issues"].values()) == 29
    with pytest.raises(ValueError, match="incomplete reason review"):
        rev.adjudicate(state, result["checks"][:-1], tmp_path / "missing.json")
    outcome = rev.adjudicate(state, result["checks"], tmp_path / "decision.json")
    assert outcome["retained"] == result["retained"]
    assert outcome["conflict_scenarios"] == result["conflict_scenarios"]


def test_patch_is_all_or_nothing():
    d = load(DECISION)
    rejected = set(d["conflict_scenarios"])
    old = rev.read(d["authors"]["gpt"])
    patches = rev.read(rev.named(PATCH))
    assert len(patches) == 15
    with pytest.raises(ValueError, match="wrong replacements"):
        rev.replace(old, patches[:-1], rejected)
    with pytest.raises(ValueError, match="wrong replacements"):
        rev.replace(old, patches + patches[:1], rejected)
    with pytest.raises(ValueError, match="recycled text"):
        rev.replace(old, [r for r in old if r["scenario_id"] in rejected], rejected)
    merged = rev.replace(old, patches, rejected)
    assert rev.sd.validate(merged, "sealed", "gpt", complete=True)["pairs"] == 1500
    assert all(sha(lines([r])) == d["retained"][r["scenario_id"]] for r in merged
               if r["scenario_id"] not in rejected)


def test_only_assigned_replacements():
    d = load(DECISION)
    for author, quota in (("gpt", 238), ("gemini", 782)):
        work = list(rev.assignments(d, author))
        assert sum(r["facts"] * r["queries"] for r in work) == quota
        assert lines(work) == (SPEC / f"rewrite-02/{author}/assignments.jsonl").read_bytes()
        assert all("pairs" not in r and "label" not in r and "split" not in r for r in work)


def test_seed_and_lock_preflight():
    assert pipe.verify_prior()["stage"] == "b1"
    assert pipe.POLICY["contrast"] == "diagnostic" and pipe.POLICY["j_wrong_max"] == 25
    assert not gate.private(SPEC / "blind.jsonl")
    assert not gate.private(ROOT / "training" / ".." / "results")


def test_s_inputs_exclude_labels_and_require_all_candidates():
    row = rev.read(rev.named(PATCH))[0]
    f = features.inputs(row)
    assert f == features.inputs(dict(row, pairs=[]))
    assert all(set(q) == {"id", "text"} for q in f["queries"])
    assert all(set(x) == {"id", "title", "content", "keywords"} for x in f["facts"])
    mapping = {i: x["id"] for i, x in enumerate(f["facts"])}
    trace = [dict(q=q["text"], base=[0], cap=7, tau=.55, ask=True, docs=[
        dict(key=i, rank=i, cos=.8, strict=1, words=False, addable=True) for i in mapping
    ]) for q in f["queries"]]
    normalized = features.normalize(row, mapping, trace)
    assert all("strict" not in d for r in normalized for d in r["docs"])
    expected = {"scenario-v1/" + "/".join(k): dict(q=q, doc=doc, y=int(p["label"] == "YES"))
                for k, q, doc, p in rev.sd.matrix([row])}
    for r in normalized:
        r["targets"] = list(rev.sd.targets(row)[r["key"].split("/")[1]])
    pipe.check_questions(normalized, dict(expected))
    with pytest.raises(ValueError, match="missing S pairs"):
        pipe.check_questions(normalized[:-1], dict(expected))
    trace[0]["docs"].pop()
    with pytest.raises(ValueError, match="missing S candidate"):
        features.normalize(row, mapping, trace)


def test_replacement_requires_both_authors_before_release(tmp_path):
    with pytest.raises(ValueError, match="wrong replacements"):
        rev.prepare(rev.named(DECISION), {"gpt": rev.named(PATCH)}, tmp_path / "review", 1)
    assert not (tmp_path / "review").exists()


def test_returned_scenes_ineligible_for_sealing():
    d = load(DECISION)
    assert not set(d["retained"]) & set(d["conflict_scenarios"])
    assert len(d["conflict_scenarios"]) == 65
    assert all(k not in d["retained"] for k in d["reason_issues"])
    assert all(k not in d["retained"] for k in d["label_disputes"])
