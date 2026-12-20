"""Offline selection guards. No checkpoints, held-out examples or GPU needed."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
import recall_policy_20261218 as policy
from evaluate_20261218 import evidence


def test_grouped_folds_and_reference():
    groups = policy.dev_rows()
    ref = policy.archived(groups)
    assert [(ref[g]["hit"], ref[g]["found"], ref[g]["multi_all"], ref[g]["wrong"])
            for g in ("J", "S")] == [(119, 133, 14, 25), (68, 95, 27, 72)]
    assert policy.fold("J", "household|en|q001") == policy.fold("J", "household|zh|q001")
    assert policy.fold("S", "m-005/q1") == policy.fold("S", "m-005/q3")
    assert all({policy.fold(g, row["key"]) for row in rows} == set(range(5)) for g, rows in groups.items())


def test_budget_never_calls_lost_coverage_a_quiet_match():
    baseline = policy.archived(policy.dev_rows())
    primary = dict(threshold=.2, **deepcopy(baseline))
    primary["J"]["found"] += 1
    quiet = dict(threshold=.4, **deepcopy(baseline))
    quiet["J"]["wrong"] -= 3
    loss = dict(threshold=.6, **deepcopy(baseline))
    loss["S"]["multi_all"] -= 1
    loss["J"]["wrong"] = 0
    noisy = dict(threshold=.05, **deepcopy(baseline))
    noisy["J"]["noise_rows"] += 1
    noisy["J"]["hit"] += 2
    picked = policy.choose([noisy, primary, quiet, loss], baseline)
    assert picked["matched"] and picked["primary"] == primary and picked["quiet"] == quiet
    failed = policy.choose([dict(noisy, threshold=.2)], baseline)
    assert not failed["within_budget"] and not failed["matched"] and failed["quiet"] is None
    partial = policy.choose([dict(loss, threshold=.2), noisy], baseline)
    assert not partial["within_budget"] and not partial["matched"] and partial["quiet"] is None
    assert partial["budget"]["threshold"] == .2
    assert partial["primary"] == partial["recall_floor"] == noisy


def test_dev_decision_is_finite_and_does_not_mutate_defaults():
    original = policy.rule.ADD, policy.rule.KEEP
    with pytest.raises(ValueError, match="invalid gaps"), policy.threshold(.37):
        policy.decide({"docs": [{}]}, [float("nan")])
    assert (policy.rule.ADD, policy.rule.KEEP) == original == (.2, .2)


def test_public_references_count_bodies_and_distinct_turns():
    rows = [dict(key="a", targets=["S1T2", "S1T3"], latest="S1T3"), dict(key="b", targets=[], latest=None)]
    shown = dict(a=["S1T2P0", "S1T2P1", "S2T1P0"], b=["S1T4P0"])
    counts = evidence(rows, shown, "lme")
    assert counts["latest_hit"] == 0 and counts["found"] == counts["hit"] == 1
    assert counts["extra"] == 3 and counts["noise_rows"] == 1 and counts["multi_all"] == 0
    loco = evidence(rows[1:], shown, "locomo")
    assert loco == dict(unlabelled=1, unlabelled_with_text=1, unlabelled_bodies=1)
