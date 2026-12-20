"""Pair-level regression checks for the opt-in 20261214 history review, without a model."""
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
import history_review as review
from v4_data import row_hashes


@pytest.mark.parametrize("original,ballot,expected", [
    ("NO", "YYY", "YES"), ("YES", "NNN", "NO"),
    ("NO", "YYU", "YES"), ("NO", "YYN", None),
    ("NO", "UUU", None), ("YES", "UUU", None),
    ("NO", "YNN", "NO"), ("NO", "YNU", "NO"), ("NO", "YUU", "NO"),
    ("YES", "NYY", "YES"), ("YES", "NUU", "YES"), ("YES", "YUU", "YES"),
    ("YES", "NNU", "YES"), ("YES", "NNY", "YES"),
])
def test_only_requested_decisions_are_applied(original, ballot, expected):
    labels = {"Y": "YES", "N": "NO", "U": "UNCERTAIN"}
    for ordering in permutations(ballot):
        votes = dict(zip(("gpt", "claude", "gemini"), map(labels.get, ordering), strict=True))
        assert review.decide(original, votes) == expected


def test_require_three_valid_votes():
    with pytest.raises(ValueError, match="schema"):
        review.decide("NO", {"gpt": "YES", "claude": "YES"})
    with pytest.raises(ValueError, match="Unknown vote"):
        review.decide("NO", {"gpt": "YES", "claude": "YES", "gemini": ""})


def test_reproduce_frozen_plan():
    assert sha256(review.PLAN.read_bytes()).hexdigest() == review.PLAN_SHA
    plan = review.build()
    assert plan == json.loads(review.PLAN.read_bytes())
    changes = plan["changes"]
    assert len({key.rsplit("/", 1)[0] for key in changes}) == 76
    assert Counter((p["bucket"], p["action"]) for p in changes.values()) == {
        ("unanimous_flip", "YES"): 32, ("unanimous_flip", "NO"): 3,
        ("two_flip_one_uncertain", "YES"): 35, ("two_flip_one_original", "DROP"): 1,
        ("all_uncertain", "DROP"): 24,
    }
    assert changes["lib_15/19/a11"]["action"] == "DROP"
    assert changes["lib_11/23/a19"]["original"] == "YES"
    assert changes["lib_11/23/a19"]["action"] == "DROP"
    assert not any(k.startswith(("lib_05/18/", "lib_10/", "lib_20/", "lib_30/")) for k in changes)


@dataclass(frozen=True)
class Pair:
    key: str
    target: int
    dev: bool = False
    task: str = "judge"
    kind: str = "example"
    ids: tuple = (1, 2)


def source():
    return dict(encoded_rows_sha256=review.BEFORE, truncated={"judge": 0})


def test_filter_at_pair_granularity_and_preserve_other_rows(monkeypatch):
    rows, expected = [], []
    for r in map(json.loads, review.VOTES.read_bytes().splitlines()):
        pair = Pair(r["pair_id"], int(r["original"] == "YES"))
        rows.append(pair)
        if r["bucket"] in ("two_flip_one_original", "all_uncertain"):
            continue
        if r["bucket"] in ("unanimous_flip", "two_flip_one_uncertain"):
            pair = replace(pair, target=1 - pair.target)
        expected.append(pair)
    rest = [Pair(f"task-v2/x{i}", i % 2) for i in range(3272)]
    rest.extend(Pair(f"dev/{i}", i % 2, dev=True) for i in range(2932))
    rows.extend(rest)
    expected.extend(rest)
    # Synthetic IDs here. The training launcher separately checks the real tokenized data.
    monkeypatch.setattr(review, "AFTER", row_hashes(expected))
    kept, receipt = review.apply_review(rows, source())
    assert kept == expected
    assert len(rows) - len(kept) == 25
    assert Counter(r.target for r in kept if not r.dev) == {1: 2482, 0: 24069}
    assert sum(r.target for r in rows if not r.dev) == 783 + 1636
    assert receipt["history_review"]["history_train"] == {"yes": 846, "no": 22433}
    assert receipt["counts"] == {"train": {"judge": 26551}, "dev": {"judge": 2932}}
    assert receipt["encoded_rows_sha256"] == row_hashes(expected)
    with pytest.raises(ValueError, match="differs"):
        review.apply_review(rows[:-1] + [replace(rows[-1], ids=(3, 4))], source())


def test_reject_bad_source_out_of_scope_or_missing_pairs(monkeypatch, tmp_path):
    key = "lib_15/19/a11"
    for bad in (dict(source(), encoded_rows_sha256={}), dict(source(), truncated={"judge": 1})):
        with pytest.raises(ValueError, match="unchanged"):
            review.apply_review([], bad)
    for bad in (Pair(key, 0, dev=True), Pair(key, 0, task="keep")):
        with pytest.raises(ValueError, match="training history only"):
            review.apply_review([bad], source())
    with pytest.raises(ValueError, match="Old target mismatch"):
        review.apply_review([Pair(key, 1)], source())
    with pytest.raises(ValueError, match="missing pair IDs"):
        review.apply_review([], source())
    damaged = tmp_path / "damaged.json"
    damaged.write_bytes(b"{}")
    monkeypatch.setattr(review, "PLAN", damaged)
    with pytest.raises(ValueError, match="history review file"):
        review.apply_review([], source())
    monkeypatch.setattr(review, "VOTES", damaged)
    with pytest.raises(ValueError, match="three-way vote file"):
        review.build()
