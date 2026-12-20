"""Scoring rules on hand-made cases. Run: python -B test_metrics.py (or pytest)."""
import math

from metrics import auroc, interval, judge, mcnemar, order, paired, reach, tie_bounds, total


def gold(*targets, latest=None):
    return dict(targets=set(targets), latest=latest)


def test_order_breaks_ties_by_candidate_id():
    assert order(["b", "a", "c"], [1.0, 1.0, 2.0]) == ["c", "a", "b"]
    assert order(["D2:1", "D10:1"], [0.5, 0.5]) == ["D10:1", "D2:1"]  # string order, fixed in plan.json


def test_judge_ranks_and_counts():
    r = judge("locomo", gold("x", "y"), ["a", "x", "b", "c", "d", "y"])
    assert (r["hit1"], r["hit5"], r["rr"], r["full"], r["found"], r["extra"]) == (0, 1, 0.5, 0, 1, 4)
    r = judge("locomo", gold("x"), ["x", "a"])
    assert (r["hit1"], r["rr"], r["full"], r["extra"]) == (1, 1.0, 1, 1)
    assert judge("locomo", gold("x"), ["a", "b", "c", "d", "e", "x"])["hit5"] == 0  # sixth place is not shown


def test_lme_slices_take_slots_but_count_once():
    g = gold("S1T2", "S3T0", latest="S3T0")
    r = judge("lme", g, ["S1T2P0", "S1T2P1", "S9T9P0", "S1T2P2", "S8T8P0", "S3T0P0"])
    assert (r["found"], r["extra"], r["full"], r["latest"], r["hit1"]) == (1, 4, 0, 0, 1)
    r = judge("lme", g, ["S9T9P0", "S3T0P1", "S1T2P0"])
    assert (r["found"], r["full"], r["latest"], r["rr"]) == (2, 1, 1, 0.5)


def test_reach_bounds():
    r = reach("lme", gold("S1T2", "S3T0", latest="S3T0"), ["S1T2P0", "S1T2P1", "S5T5P0"])
    assert (r["pool"], r["inside"], r["full"], r["latest"]) == (3, 1, 0, 0)
    many = gold(*"abcdef")
    assert reach("locomo", many, list("abcdefg"))["full"] == 0  # six targets never fit in five slots
    assert reach("locomo", gold("a"), [])["inside"] == 0


def test_total_and_paired():
    a = {"1": judge("locomo", gold("x"), ["x"]), "2": judge("locomo", gold("x"), ["a", "x"])}
    b = {"1": judge("locomo", gold("x"), ["a"]), "2": judge("locomo", gold("x"), ["x"])}
    assert total(list(a.values()))["mrr"] == 0.75
    p = paired(a, b, ["1", "2"])
    assert (p["hit5"]["gained"], p["hit5"]["lost"], p["hit1"]["gained"], p["hit1"]["lost"]) == (1, 0, 1, 1)
    assert p["mrr"][0] == 0.25 and p["mrr"][1] <= 0.25 <= p["mrr"][2]


def test_mcnemar_exact():
    assert mcnemar(0, 0) == 1.0 and mcnemar(3, 3) == 1.0
    assert math.isclose(mcnemar(5, 0), 2 / 32) and math.isclose(mcnemar(1, 8), 2 * 10 / 512)


def test_bootstrap_is_seeded():
    d = [1, 0, 0, -1, 1, 1, 0, 1]
    assert interval(d) == interval(d) and interval([]) == [0.0, 0.0, 0.0]


def test_tie_bounds():
    g = {"q": gold("x")}
    r = tie_bounds("locomo", g, {"q": ["a", "x", "b"]}, {"q": [1.0, 1.0, 0.0]}, ["q"])
    assert r == dict(top_tied=1, hit1=[0, 1], hit5=[1, 1])


def test_auroc_counts_ties_half():
    r = auroc([2.0, 1.0], [1.0, 0.0])
    assert (r["wins"], r["ties"], r["pairs"], r["auroc"]) == (3, 1, 4, 0.875)


if __name__ == "__main__":
    for name, check in sorted(globals().items()):
        if name.startswith("test_"):
            check()
    print("OK")
