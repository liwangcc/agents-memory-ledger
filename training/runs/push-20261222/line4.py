"""WSL. Line 4 of PLAN.md over the scores read.py left for `history`: J-H and J-T by the replay of 2026-12-18, ten candidates
a question, whole questions only.   line4.py <adapter> <whole cut>    Fixed before any score: hits are J-H questions with a right
fact among the first five; wrong facts are all of J-H's, the ones shown to its empty questions too; agreements are J-T's 25."""
import json, sys
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[2]
import read
def main(name, whole):
    rows, pairs = read.history(), read.pairs("history"); got = {}
    for n, cut in (("shipped", .10), (name, float(whole))):
        s = dict(zip(pairs, json.loads((H / f"work/scores-history-{n}.json").read_text()), strict=True))
        import evaluate_20261218 as old
        m = old.regression(rows, {r["key"]: [s[r["q"], d["doc"]] for d in r["docs"]] for r in rows}, cut)["metrics"]; got[n] = m["test"]["hit5"], m["test"]["nontarget_full"], m["tasks"]["targets_in_full"]
        print(n, cut, "J-H", {k: m["test"][k] for k in ("hit5", "wrong_full_answerable", "nontarget_full", "noise_rows")}, "J-T", {k: m["tasks"][k] for k in ("targets_in_full", "nontarget_full", "confused_rows")})
    m = json.loads((ROOT / "results/sidecar-20261220/threshold.json").read_text())["cuts"]["0.1"]; print("shipped as archived: J-H hits, wrong, J-T", m["test"]["hit5"], m["test"]["nontarget_full"], m["tasks"]["targets_in_full"])
    a, b = got["shipped"], got[name]; print("4 old questions:", "FAIL" if b[0] < a[0] - 3 or b[2] < a[2] - 2 or b[1] > a[1] + 2 else "PASS" if b[1] <= a[1] else f"{b[1] - a[1]} wrong more: PASS only if lines 1 to 3 do (PLAN-2.md)")
if __name__ == "__main__": main(*sys.argv[1:])
