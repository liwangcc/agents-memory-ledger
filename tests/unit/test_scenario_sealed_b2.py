"""Immutable B2 data checks. Training scenarios only, no private acceptance inputs."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
import scenario_pipeline as pipeline
import scenario_revision as rev
from scenario_keywords import SPEC, load
from task_recall import lines, sha

LAST = SPEC / "review-05"
PRIVATE = LAST / "combined/private"
SEAL = "c481d769f3d4c6cdd135e3913ab2437dcfacab24bebd4955c873d4effa0096cf"
PAIRS = "b4d74213ff4101369db7a71aba995890a7223e7ff3823c0b6176f9b957f681c2"


def test_fifth_round_review_and_full_final_evidence(tmp_path):
    d = rev.verified(PRIVATE / "decision.json", "b59eafa5e4966342123addd0b0fea6339dbe2930231c00c2fdec7f0d3d4c8c15")
    lock = rev.verified(LAST / "private/review-lock.json",
                        "6f601e2f03455b546ec814454dc0fcd72a3f846116fc2fda132dbaa4e9329618")
    prior = rev.verified(*rev.pair(d["carry"]))
    assert d["carry"] == lock["previous"]
    assert rev.verified(*rev.pair(d["audit"]))["new_reviews"] == lock["reviews"]
    assert rev.verified(*rev.pair(lock["version"]))["replacements"] == {"gemini": lock["source"]}
    assert lock["source"][1] in rev.pair(lock["author_manifest"])[0].read_text("utf8")
    assert lines(list(rev.assignments(prior, "gemini"))) == (SPEC / "rewrite-05/gemini/assignments.jsonl").read_bytes()
    archived = {tuple(e["key"]): e for e in rev.inventory(prior)["evidence"]}
    rows = rev.inventory(d)["evidence"]
    new = [e for e in rows if e["key"][0] in prior["conflict_scenarios"]]
    assert [e["review"] for e in new] == rev.read(lock["reviews"]["gpt"])
    assert len(new) == 89 and len(rows) == d["reviewed"] == d["retained_pairs"] == 3000
    assert all(e == archived[tuple(e["key"])] for e in rows if e["key"][0] in prior["retained"])
    assert all(e["original"]["label"] == e["review"]["label"] in ("YES", "NO") for e in rows)
    assert not d["conflict_scenarios"] and not d["reason_issues"] and not d["label_disputes"]
    replay = tmp_path / "decision.json"
    rev.adjudicate(load(PRIVATE / "state.json"), d["checks"], replay, d["carry"])
    assert replay.read_bytes() == (PRIVATE / "decision.json").read_bytes()
    assert sha(lines(rows)) == d["evidence_sha256"] == rev.file_sha(pipeline.SEALED / "reviews.jsonl")


def test_seal_to_training_projection():
    manifest = rev.verified(pipeline.SEALED / "manifest.json", SEAL)
    assert manifest["stats"]["pairs"] == manifest["encoding"]["count"] == 3000
    assert manifest["encoding"]["maximum"] == 290
    assert manifest["reason_audit_sha256"] == rev.file_sha(PRIVATE / "decision.json")
    assert manifest["isolation_sha256"] == rev.file_sha(LAST / "private/isolation.json")
    isolation = load(LAST / "private/isolation.json")
    assert isolation["passed"] and not isolation["quarantine"] and isolation["inputs"] == manifest["authors"]
    assert pipeline.projection(SEAL) == pipeline.fit.PAIRS.read_bytes()
    rows = list(rev.sd.read_lines(pipeline.fit.PAIRS, PAIRS))
    assert all(set(x) == {"key", "q", "doc", "y", "split"} for x in rows)
    assert Counter(x["split"] for x in rows) == {"train": 2714, "dev": 286}
    assert sum(x["y"] for x in rows) == 960
    expected = {r[0]: r[1:] + (split,) for split in ("train", "dev")
                for r in pipeline.expand(pipeline.SEALED, SEAL, split)}
    placements = {}
    for r in rows:
        assert expected.pop(r["key"]) == (r["q"], r["doc"], r["y"], r["split"])
        sid = r["key"].split("/")[1]
        assert placements.setdefault(sid, r["split"]) == r["split"]
    assert not expected
    for writer in ("g", "m"):
        assert Counter(v for k, v in placements.items() if k.startswith(writer + "-")) == {"dev": 10, "train": 90}
