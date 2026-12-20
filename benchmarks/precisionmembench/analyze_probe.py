"""Separation versus calibration of judge_probe.py outputs: does a judge rank the relevant beliefs above the others
(AUC), and where do its raw logits fall against the gate's fixed threshold (judged_recall, fitted on the 0.6B judge)?

    python benchmarks/precisionmembench/analyze_probe.py <probe.json> ...

The gate keeps a candidate at p >= 0.2, p = sigmoid(0.5502*strict + 0.5578*words + 2.3547*closest - 2.1772): a
candidate the word stream did not admit and that is not the closest needs strict >= 1.44."""
import json
import math
import statistics
import sys

BAR = (math.log(0.2 / 0.8) + 2.1772) / 0.5502  # strict needed with neither words nor closest: 1.4375


def auc(pos: list, neg: list) -> float:
    """Probability that a random relevant pair outscores a random other one (ties count half)."""
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def report(path: str) -> None:
    data = json.loads(open(path, encoding="utf-8").read())
    rows = [r for r in data["rows"] if r["strict"] is not None]
    pos, neg = [r["strict"] for r in rows if r["relevant"]], [r["strict"] for r in rows if not r["relevant"]]
    cases = {}
    for r in rows:
        cases.setdefault(r["case"], []).append(r)
    per_case = [auc([r["strict"] for r in c if r["relevant"]], [r["strict"] for r in c if not r["relevant"]])
                for c in cases.values() if any(r["relevant"] for r in c) and not all(r["relevant"] for r in c)]
    top1 = [max(c, key=lambda r: r["strict"])["relevant"] for c in cases.values() if sum(r["relevant"] for r in c) == 1]
    best = max(sorted(set(pos + neg)), key=lambda t: 2 * sum(p >= t for p in pos) /
               (len(pos) + sum(p >= t for p in pos + neg) or 1))
    def at(t):
        tp, fp = sum(p >= t for p in pos), sum(n >= t for n in neg)
        return f"threshold {t:+.2f}: relevant kept {tp}/{len(pos)}, others kept {fp}/{len(neg)}"
    print(f"== {data['mode']}: {len(pos)} relevant / {len(neg)} other pairs over {len(cases)} queries")
    print(f"  strict logit  relevant median {statistics.median(pos):+.2f} (p10 {sorted(pos)[len(pos) // 10]:+.2f})"
          f"  others median {statistics.median(neg):+.2f} (p90 {sorted(neg)[len(neg) * 9 // 10]:+.2f})")
    print(f"  pooled AUC {auc(pos, neg):.3f}   mean per-query AUC {statistics.mean(per_case):.3f} "
          f"(n={len(per_case)})   top-1 right {sum(top1)}/{len(top1)} single-target queries")
    print(f"  gate bar  {at(BAR)}")
    print(f"  best F1   {at(best)}")
    cos_pos = [r["cos"] for r in rows if r["relevant"] and r["cos"] is not None]
    cos_neg = [r["cos"] for r in rows if not r["relevant"] and r["cos"] is not None]
    print(f"  cosine (BGE-M3, same for every mode) pooled AUC {auc(cos_pos, cos_neg):.3f}")


if __name__ == "__main__":
    assert auc([2, 3], [1]) == 1.0 and auc([1], [1]) == 0.5 and abs(BAR - 1.4375) < 1e-3
    for path in sys.argv[1:]:
        report(path)
