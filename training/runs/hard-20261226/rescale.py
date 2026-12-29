"""A new adapter's readings put back on the shipped one's scale, so that the product's limits mean what they did: a rising line of knots from what both read of the same pairs, no label used.
    python rescale.py <pairs.jsonl with "was"> <readings of read_pairs.py: {place: logit}> <out.json>
The pairs are of banks that are trained on and of the old training questions (hold_only.py), none of a set that picks or proves. Between two knots by a straight line, beyond the ends by their distance.
Trained on from it, an adapter lifts what is read from -3 to 3 by about two and lowers what is over 6: right and wrong alike. Under the shipped limits 20261226's control gave 132 right facts fewer
of 2,300 old ones at as many wrong; put back, as many."""
import bisect, json, statistics, sys
from pathlib import Path


def fit(pairs):
    """*pairs*: [(the new reading, the shipped one's)] -> [[new, shipped], ...]"""
    xs = sorted(pairs); knots = []
    for lo in [-99.0] + [q / 2 for q in range(-22, 19)]:
        hi = -11.0 if lo == -99 else lo + .5 if lo < 9 else 99.0; some = xs[bisect.bisect_left(xs, (lo, -99.0)):bisect.bisect_left(xs, (hi, -99.0))]
        if len(some) >= 40: knots.append([statistics.mean(v for v, _ in some), statistics.mean(w for _, w in some)])
    for i in range(1, len(knots)): knots[i][1] = max(knots[i][1], knots[i - 1][1] + .01)
    return [[round(a, 3), round(b, 3)] for a, b in knots]


def put(knots, v):
    i = min(max(bisect.bisect_right([a for a, _ in knots], v), 1), len(knots) - 1); (a, b), (c, d) = knots[i - 1], knots[i]
    return b + v - a if v < a else d + v - c if v > c else b + (v - a) * (d - b) / (c - a)


def main(pairs, readings, out):
    rows = [json.loads(l) for l in Path(pairs).read_text(encoding="utf-8").splitlines()]; got = {int(k): v for k, v in json.loads(Path(readings).read_text()).items()}; knots = fit([(got[i], r["was"]) for i, r in enumerate(rows)])
    Path(out).write_text(json.dumps(knots)); print(len(rows), "pairs,", len(knots), "knots; the shipped adapter's word where the new one says", {v: round(put(knots, v), 1) for v in (-10, -6, -4, -2, 0, 2, 4, 6, 8)})


if __name__ == "__main__":
    assert put([[0, 1], [2, 5]], 1) == 3 and put([[0, 1], [2, 5]], -1) == 0 and put([[0, 1], [2, 5]], 4) == 7; main(*sys.argv[1:])
