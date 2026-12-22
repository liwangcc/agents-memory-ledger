"""PLAN.md's push rules on run.py's readings: the first query at the shipped threshold, the pieces at a higher one.

    confirm.py <dev|test> <groups>

Counts only. Intervals resample groups, whose twelve messages are not independent.
"""
import json
import random
import sys

import report
import run
from rules import ways

RULES = {"today": ("whole", None), "B sentences": ("whole", "whole + sentences"), "A cleaned sentences": ("particles off", "both off + its sentences"),
         "A5 five pairs": ("particles off", "both off + its sentences", 5), "B5 five pairs": ("whole", "whole + sentences", 5)}
PIECE_CUT = .40


def nearest(reads, pairs):
    """The readings of the *pairs* (piece, fact) pairs closest by cosine: all a judge would be asked beside the whole."""
    every = sorted(((f["cos"] or 0, n, i) for n, r in enumerate(reads) if r and r["ask"] for i, f in enumerate(r["facts"])),
                   key=lambda x: (-x[0], x[1:]))[:pairs]
    return [dict(r, facts=[f for i, f in enumerate(r["facts"]) if any(e[1:] == (n, i) for e in every)])
            for n, r in enumerate(reads) if r]


def shown(got, w, first, rest, pairs=None):
    out = report.push([got[q]["read"] for q in w[first]])
    if rest:
        reads = [got[q]["read"] for q in w[rest] if q not in w[first]]
        more = report.push(reads if pairs is None else nearest(reads, pairs), cut=PIECE_CUT)
        out = (out + [f for f in more if f not in out])[:5]
    return out


def main(which, size):
    got = {r["q"]: r for r in map(json.loads, (run.HERE / "work" / f"{which}-push.jsonl").read_text(encoding="utf-8").splitlines())}
    items = [(g, side, kind, ways(m)) for g, side, kind, m in run.messages(which, int(size))]
    names = sorted({g for g, *_ in items})
    table = {}
    for name, rule in RULES.items():
        for g, side, kind, w in items:
            s = shown(got, w, *rule)
            table[name, g, side, kind] = (g + "/fact" in s, len(s) - (g + "/fact" in s))
    print("groups", len(names), "| right / wrong / others by", *(("clean",) + run.NOISE), "noisy")
    for name in RULES:
        cells = []
        for kinds in [(k,) for k in ("clean",) + run.NOISE] + [run.NOISE]:
            at = lambda side, i: sum(table[name, g, side, k][i] for g in names for k in kinds)
            cells.append(f"{at('yes', 0)}/{at('no', 0)}/{at('yes', 1) + at('no', 1)}")
        print(f"{name:22}", *cells)
    rng = random.Random(0)
    for new, old in (("A cleaned sentences", "today"), ("B sentences", "today"), ("A cleaned sentences", "B sentences"),
                     ("A5 five pairs", "today"), ("B5 five pairs", "today"), ("A5 five pairs", "B5 five pairs")):
        for side in ("yes", "no"):
            for label, kinds in (("noisy", run.NOISE), ("clean", ("clean",))):
                by = [sum(table[new, g, side, k][0] - table[old, g, side, k][0] for k in kinds) for g in names]
                draws = sorted(sum(rng.choices(by, k=len(by))) for _ in range(5000))
                print(f"{new} - {old} | {'right' if side == 'yes' else 'wrong'} {label}: {sum(by):+d} [{draws[125]:+d}, {draws[4874]:+d}]")


if __name__ == "__main__":
    main(*sys.argv[1:])
