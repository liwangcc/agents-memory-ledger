"""Regression checks use synthetic receipts and need neither a service nor model packages."""
import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "benchmarks" / "run.py"
spec = importlib.util.spec_from_file_location("recall_benchmark", SCRIPT)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

FIXTURE = {"facts": [{"id": fid} for fid in ("a", "b", "c")],
           "queries": [{"id": "both", "targets": ["a", "b"]}, {"id": "none", "targets": []}]}


def receipt():
    rows = [{"qid": qid, "shown": shown.copy(), "tail": [], "pointers": [], "ms": 1}
            for _ in range(2) for qid, shown in (("both", ["a", "b"]), ("none", []))]
    return {"rows": rows, "summary": bench.summarize(rows, FIXTURE, 2), "repeats": 2,
            "device": "cpu", "fixture_sha256": "fixture"}


@pytest.mark.parametrize("index, change, expected", [
    (2, {"shown": ["a"]}, "lost or lower-ranked targets"),
    (2, {"shown": ["b", "a"]}, "lost or lower-ranked targets"),
    (2, {"shown": ["a", "b", "c"]}, "new non-target facts"),
    (3, {"shown": ["b"]}, "new non-target facts"),
    (3, {"pointers": ["c"]}, "new non-target pointers"),
])
def test_first_pass_metrics_cannot_hide_a_later_regression(index, change, expected):
    old = receipt()
    new = deepcopy(old)
    new["rows"][index].update(change)
    assert bench.summarize(new["rows"], FIXTURE, 2) == old["summary"]
    issues = bench.regressions(old, new, FIXTURE)
    assert len(issues) == 1 and "round 2" in issues[0] and expected in issues[0]


def test_improvement_elsewhere_does_not_cancel_a_new_false_positive():
    old, new = receipt(), receipt()
    old["rows"][0]["shown"].append("c")
    new["rows"][1]["shown"].append("c")
    assert bench.regressions(old, new, FIXTURE) == ["round 1, none: new non-target facts ['c']"]
    assert bench.regressions(old, receipt(), FIXTURE) == []


def test_a_target_pointer_can_be_promoted_but_must_not_disappear():
    old, new = receipt(), receipt()
    old["rows"][0].update(shown=["a"], pointers=["b"])
    assert bench.regressions(old, new, FIXTURE) == []
    new["rows"][0]["shown"] = ["a"]
    assert bench.regressions(old, new, FIXTURE) == ["round 1, both: lost target pointers ['b']"]


def test_different_mode_duplicate_output_and_incomplete_detail_are_rejected():
    old = receipt()
    with pytest.raises(ValueError, match="device"):
        bench.regressions(old, {**old, "device": "other"}, FIXTURE)
    dup = receipt()
    dup["rows"][-1]["shown"] = ["c", "c"]
    with pytest.raises(ValueError, match="invalid fact IDs"):
        bench.regressions(old, dup, FIXTURE)
    legacy = receipt()
    for row in legacy["rows"]:
        del row["tail"], row["pointers"]
    assert bench.regressions(legacy, old, FIXTURE) == []
    with pytest.raises(ValueError, match="lacks baseline detail"):
        bench.regressions(old, legacy, FIXTURE)


def test_receipts_are_bound_to_the_same_fixture_and_order(tmp_path):
    path = tmp_path / "receipt.json"
    report = receipt()
    path.write_text(json.dumps(report), encoding="utf-8")
    assert bench.verified(path, "fixture", FIXTURE) == report
    with pytest.raises(ValueError, match="mismatch"):
        bench.verified(path, "other", FIXTURE)
    report["rows"].reverse()
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="query order"):
        bench.verified(path, "fixture", FIXTURE)
