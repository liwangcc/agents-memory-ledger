"""Validate the new dispatch against the frozen INT8 J-H/J-T logits and reproduce the old dispatch."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "src")]
from evaluate_20261218 import OUT, historical, regression, load, file_sha
from report_20261218 import routed
from scenario_keywords import save

name = "old-instinct-2b-int8"
path = OUT / "evaluation" / name / "history.json"
comparison = load(OUT / "comparison.json")
assert file_sha(path) == comparison["results_sha256"][path.relative_to(OUT).as_posix()]
raw = load(path)
adapter = load(OUT / "frozen.json")["models"][name]["model"]["sha256"]
rows, _ = historical()
report = {}
for cut in (.20, .10):
    result = regression(rows, raw["logits"], cut)
    if cut == .20:
        assert result == raw["results"]["0.2"]
    else:
        for r in rows:
            key = r["key"]
            assert routed(r, raw["logits"][key], "instinct-2b-int8", adapter) == (
                result["full"][key], result["pointers"][key])
    report[str(cut)] = result["metrics"]
    print(cut, report[str(cut)])
save(ROOT / "results/sidecar-20261220/threshold.json", dict(adapter=adapter, source=file_sha(path), cuts=report))
