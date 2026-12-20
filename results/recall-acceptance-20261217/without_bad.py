"""R-A2 scored without the questions the user's review (2026-12-18, ../labeler-pilot-20261217/user-review.json)
found mislabelled. The registered verdict stays as written in report.json; this is the extra column PLAN.md asks
for when bad questions turn up. Labels are not edited.

    python without_bad.py     # writes report-without-bad.json"""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "recall-acceptance-20261216"))
import report as r1  # noqa: E402

review = json.loads((HERE.parent / "labeler-pilot-20261217/user-review.json").read_text(encoding="utf-8"))
bad = sorted({r["qid"] for r in review.values() if r["set"] == "R-A2" and r["user"] != r["adjudicated"]})
labels = json.loads((HERE / "labels.json").read_text(encoding="utf-8"))["questions"]
questions = r1.pooled(labels, json.loads((HERE / "pooled.json").read_text(encoding="utf-8")))
kept = {k: q for k, q in questions.items() if k not in bad}
scores = {}
for path in sorted((HERE / "runs").glob("*.json")):
    run = json.loads(path.read_text(encoding="utf-8"))
    rows = {r["qid"]: (r["shown"], r["pointers"]) for part in run["runs"] for r in part["rows"]}
    scores[run["mode"]] = r1.score({k: rows[k] for k in kept}, kept)
out = dict(bad_questions=bad, questions=len(kept), scores=scores,
           M3_vs_M0=r1.verdict(scores["ledger"], scores["ledger-2b-e3-int8"]))
(HERE / "report-without-bad.json").write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8")
print(json.dumps(out, indent=1))
