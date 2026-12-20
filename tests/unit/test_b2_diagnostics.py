"""B2 development diagnostics use only the public development partition and abstract IDs."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
import b2_diagnostics as diag
import b2_development_deltas as deltas


def test_replay_live_matrix_on_both_axes():
    with diag.local.local_recipe():
        p = diag.flow
        lock = p.verify_lock()
        j, s = p.questions(lock["inputs"]["registration"])
        budget = p.load(p.BUDGET)
        stats = diag.matrix_contrasts(s, budget["receipts"], budget["scores"])
        assert stats["by_question"] == dict(correct=88, both=71, neither=1, reverse=2,
                                            higher=152, tie=0, lower=10, comparisons=162, groups=68)
        assert stats["by_fact"] == dict(correct=160, both=108, neither=3, reverse=3,
                                        higher=250, tie=1, lower=23, comparisons=274, groups=65)
        scores = {r["key"]: {d["key"]: d["A"] for d in r["docs"]} for r in j}
        metrics, receipt = p.s.j_metrics(j, scores)
        result = diag.summarize(j, receipt, scores)
        totals = result["slices"]["all"]
        assert all(totals[k] == v for k, v in metrics.items())
        assert totals["target_pointer"] == 7 and totals["missing_at5"] == 23
        assert totals["target_share_excluding_allowed"] == pytest.approx(133 / 158)
        assert totals["target_recall_full"] == pytest.approx(133 / 156)


def test_top_five_tail_pointer_missing_and_optional():
    k = "dev|zh|q"
    docs = [dict(key=str(i), rank=i, words=False, addable=True, cos=.5) for i in range(7)]
    row = dict(key=k, targets=["5", "6", "missing"], ok=["0"], docs=docs, ask=True, base=[])
    scores = {k: {str(i): 5 if i < 6 else 0 for i in range(7)}}
    shown = {k: dict(full=list("012345"), pointers=["6"])}
    result = diag.summarize([row], shown, scores)
    totals = result["slices"]["all"]
    assert (totals["H"], totals["U"], totals["W"], totals["allowed"]) == (0, 1, 4, 1)
    assert result["missed_by_reason"] == dict(tail=1, below_threshold=1, not_a_candidate=1)
    assert [x["location"] for x in result["missed"]] == ["tail", "pointer", "absent"]
    shown[k]["pointers"].append("5")
    with pytest.raises(ValueError, match="invalid receipt"):
        diag.summarize([row], shown, scores)


def test_pointer_only_zero_target_is_exact_but_disturbed():
    k = "dev|en|q"
    row = dict(key=k, targets=[], docs=[dict(key="f")])
    result = diag.summarize([row], {k: dict(full=[], pointers=["f"])}, {k: {}})
    totals = result["slices"]["zero"]
    assert (totals["E"], totals["Z"], totals["Zany"], totals["pointer_only"]) == (1, 0, 1, 1)
    assert result["slices"]["all"]["target_share_excluding_allowed"] is None


def test_ranking_excludes_other_targets_and_allowed_items():
    row = dict(key="a", docs=[dict(key=f) for f in "abcdef"], targets=["a", "b"], ok=["c"])
    scores = {"a": dict(a=-5, b=0, c=1, d=-5, e=-4, f=-6)}
    counts, ranks = deltas.relationships([row], scores)
    assert counts == dict(higher=4, lower=1, tie=1)
    assert ranks["a", "a"] == dict(negatives_higher=1, negatives_tied=1, negatives=3)
    assert ranks["a", "b"]["negatives_higher"] == 0
    del scores["a"]["a"]
    with pytest.raises(ValueError, match="incomplete"):
        deltas.relationships([row], scores)


def test_scene_delta_counts_target_and_noise_independently():
    docs = [dict(key=f) for f in "abc"]
    rows = [dict(key="x/1", targets=["a", "b"], docs=docs), dict(key="x/2", targets=[], docs=docs)]
    before = {"x/1": dict(full=["a", "b", "c"]), "x/2": dict(full=["a"])}
    after = {"x/1": dict(full=["b"]), "x/2": dict(full=[])}
    assert deltas.scene_changes(rows, before, after) == {"x": dict(exact=1, noise=-2, targets=-1)}
