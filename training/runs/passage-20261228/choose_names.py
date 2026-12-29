"""choose.py once more with the facts found by names (PICK-names.md): the text is on300, what is picked is which two facts are read and the decision.
    python choose_names.py <folder of pick_hard.py> <plan.json> <read by names.jsonl> [<plan.json> <read by names.jsonl> of a set that is only looked at] ..."""
import collections, json, sys
from pathlib import Path

import choose as c

TEXT = "on300"


def loaded(plan, readings, order, most=2):
    found = {(r["set"], r["id"]): dict(r, found=r["found"][order][:most]) for r in map(json.loads, Path(readings).read_text(encoding="utf-8").splitlines())}; rows = c.rows(plan, found)
    for r in rows: r["long"] = found.get((r["set"], r["m"]["id"]), {}).get("n", 1) >= 3
    return rows


def main(plan, readings, *more):
    plan = json.loads(Path(plan).read_text(encoding="utf-8")); every = {(o, most): loaded(plan, readings, o, most) for o in ("rare", "near") for most in (2, 3, 4)}; half = {o: [[r for r in v if r["half"] == h] for h in (0, 1)] for o, v in every.items()}; value = lambda d: sum(x[0] for x in d) - .5 * sum(x[1] for x in d); tried = []
    for o in every: print(f"{o}: {len(every[o])} messages, a fact found in {sum(bool(r['found']) for r in every[o])}, {sum(len(r['found']) for r in every[o])} facts")
    print("\n== the half that picks ==")
    for o in every:
        for cut in c.CUTS:
            for least in c.LEAST:
                pick = half[o][0]; d = [c.play(r, TEXT, cut, least) for r in pick]; over, bad = c.over(pick, d); tried.append((o, cut, least, d, over, bad))
                print(f"   {o[0]} first, {o[1]} facts, from {cut:.2f}, logit {'any' if least is None else least}: right {sum(x[0] for x in d):+d} {c.span(d, pick, 0)}, wrong {sum(x[1] for x in d):+d} {c.span(d, pick, 1)}, worth {value(d):+.1f}, {'allowed' if not over and not bad else f'over by {over:.1f}, surely more wrong in {bad}'}")
    fine = [t for t in tried if not t[4] and not t[5]]; o, cut, least, d, *_ = max(fine, key=lambda t: (value(t[3]), -sum(x[1] for x in t[3]))) if fine else min(tried, key=lambda t: (t[4], -value(t[3])))
    print(f"\n{'CHOSEN' if fine else 'NONE ALLOWED, the closest'}: {o[0]} first, {o[1]} facts, from {cut}, logit {least}"); parts = [("the half that picks", half[o][0]), ("THE OTHER HALF (looked at once before, by rare words)", half[o][1])]
    for p, r in zip(more[::2], more[1::2]): parts.append((f"ONLY LOOKED AT: {Path(p).stem}", [x for x in loaded(json.loads(Path(p).read_text(encoding='utf-8')), r, *o)]))
    for name, some in parts:
        print(f"\n== {name} =="); d, e = ([c.play(r, k, cut, least) for r in some] for k in (TEXT, "sentence")); c.tabled(some, d, e)
        for what, keep in (("three sentences and more", True), ("fewer", False)): ids = [i for i, r in enumerate(some) if r["long"] == keep]; v, w = [some[i] for i in ids], [d[i] for i in ids]; print(f"   messages of {what}: {len(v)}, right {sum(x[0] for x in w):+d} {c.span(w, v, 0)}, wrong {sum(x[1] for x in w):+d} {c.span(w, v, 1)}, pairs added {sum(x[2] for x in w) / max(1, len(v)):.2f}")


if __name__ == "__main__": main(*sys.argv[2:])
