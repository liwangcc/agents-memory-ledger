"""Which passage and which decision, on one half of the messages, and what the other half says of it: PICK.md. No card.
    python choose.py <folder of pick_hard.py> <plan.json of pick_hard.py> <passages.jsonl>
What main gives stays; a fact read with a passage is added where it passes. Right and wrong are replay.tell's; the intervals draw the topics again 2,000 times."""
import collections, json, math, sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import pick_hard as p
from replay import CAP, chance, given, interval, load, messages, tell

TEXTS, CUTS, LEAST = ("on150", "on300", "back150", "back300"), (.10, .40), (None, 0., 1., 1.5, 2.); LOCOMO, FAR, SURE = ("one", "two"), 5.0, 3.0


def adds(x, k, cut, least, best):
    """Whether the fact *x* found is given for what it reads with the text *k* (PICK.md, second part, 6 and 7)."""
    _, asked, words, fits, s, _ = x["reads"][k]
    return bool(asked and (fits or s >= SURE) and chance(s, words, False) >= cut and (least is None or s >= least) and not s < min(0., best - FAR))


def rows(plan, found):
    """Every message of the plan: {set, kind, half, group, m, main, best, found, was}."""
    side, out = p.halves(plan), []
    for key, s in plan["sets"].items():
        rec = {k: v for r in s["records"] for k, v in load(str(Path(plan["root"]) / "e0" / f"{r}.jsonl")).items()}
        for m in messages(s["path"], s["name"]):
            r = rec.get(m["id"])
            if r is None or r["degraded"]: continue
            half = side[key, m["id"]] if s["kind"] == "old" else 0 if m["store"][-2:] in s["pick"] else 1 if m["store"][-2:] in s["look"] else None
            if half is None: continue
            main = given(r, acts=True); f = found.get((key, m["id"])); out.append(dict(set=key, kind=s["kind"], half=half, group=m.get("group") or m["id"], m=m, main=main, best=max((x[6] for x in r["reads"] if x[0] == "whole"), default=0.), found=f["found"] if f else [], long=f is not None, was=tell(m, main)))
    return out


def play(r, k, cut, least):
    """(right gained, wrong gained, pairs read that main does not read)"""
    room = CAP - len(r["main"]); more = [x["fact"] for x in r["found"] if adds(x, k, cut, least, r["best"])][:max(0, room)]; now = tell(r["m"], [*r["main"], *more])
    return now[0] - r["was"][0], now[1] - r["was"][1], sum(x["reads"][k][1] and not x["reads"][k][5] for x in r["found"])


def ends(t): lo, hi = t[1:-1].split(" to "); return int(lo), int(hi)
MADE = {}
def span(d, some, i): key = (tuple(x[i] for x in d), tuple(r["group"] for r in some)); MADE[key] = MADE.get(key) or interval(key[0], [r["group"] for r in some]); return MADE[key]


def over(some, d):
    """How many wrong facts past the bounds, and the sets where wrong is surely more."""
    by, bad, out = collections.defaultdict(list), [], 0.
    for r, x in zip(some, d): by[r["set"]].append((r, x))
    for key, v in by.items():
        w = sum(x[1] for _, x in v); allowed = max(1, .03 * (sum(r["was"][1] for r, _ in v) if key in LOCOMO else sum(len(r["m"]["right"]) for r, _ in v))); out += max(0, w - allowed)
        if w > 3 and ends(span([x for _, x in v], [r for r, _ in v], 1))[0] > 0: bad.append(key)  # three topics or fewer: one draw in twenty has none of them, the interval holds 0
    return out, bad


def tabled(some, d, e):
    """Set by set: the passage, and the sentence alone under the same decision."""
    print(f"   {'set':12s} msgs (3+ sentences) | main right / wrong | the passage: right, wrong | the sentence alone: right, wrong")
    def line(name, ids): v, w, u = ([x[i] for i in ids] for x in (some, d, e)); print(f"   {name:12s} {len(v):4d} ({sum(r['long'] for r in v):4d}) | {sum(r['was'][0] for r in v):4d} / {sum(r['was'][1] for r in v):3d} | {sum(x[0] for x in w):+3d} {span(w, v, 0):13s} {sum(x[1] for x in w):+3d} {span(w, v, 1):13s} | {sum(x[0] for x in u):+3d} {span(u, v, 0):13s} {sum(x[1] for x in u):+3d} {span(u, v, 1)}")
    for key in dict.fromkeys(r["set"] for r in some): line(key, [i for i, r in enumerate(some) if r["set"] == key])
    for kind in ("new", "old"): line(f"all {kind}", [i for i, r in enumerate(some) if r["kind"] == kind])
    line("ALL", range(len(some))); long = [i for i, r in enumerate(some) if r["long"]]
    print(f"   pairs added a message: the passage {sum(x[2] for x in d) / len(long):.2f} of those of three sentences and more, {sum(x[2] for x in d) / len(some):.2f} of all; the sentence {sum(x[2] for x in e) / len(long):.2f}, {sum(x[2] for x in e) / len(some):.2f}")
    net = [2 * (x[0] - y[0]) - (x[1] - y[1]) for x, y in zip(d, e)]; print(f"   passage against sentence, twice right less wrong: {sum(net):+d} {interval(net, [r['group'] for r in some])}")


def main(plan, readings):
    plan = json.loads(Path(plan).read_text(encoding="utf-8")); found = {(r["set"], r["id"]): r for r in map(json.loads, Path(readings).read_text(encoding="utf-8").splitlines())}; every = rows(plan, found); halves = [[r for r in every if r["half"] == h] for h in (0, 1)]; pick, look = halves
    print(f"{len(every)} messages, {sum(r['long'] for r in every)} of three sentences and more; {sum(len(r['found']) for r in every)} facts found; {sum(len({x['reads'][k][0] for k in x['reads']}) for r in every for x in r['found'])} texts of different length"); value = lambda d: sum(x[0] for x in d) - .5 * sum(x[1] for x in d); tried = []
    for k in ("sentence", *TEXTS):
        for cut in CUTS:
            for least in LEAST: d = [play(r, k, cut, least) for r in pick]; tried.append((k, cut, least, d, *over(pick, d)))
    print("\n== the half that picks: every setting =="); [print(f"   {k:9s} from {cut:.2f}, logit {'any' if least is None else least}: right {sum(x[0] for x in d):+d} {span(d, pick, 0)}, wrong {sum(x[1] for x in d):+d} {span(d, pick, 1)}, worth {value(d):+.1f}, {'allowed' if not o and not bad else f'over by {o:.1f}, surely more wrong in {bad}'}") for k, cut, least, d, o, bad in tried]
    some = [t for t in tried if t[0] != "sentence"]; fine = [t for t in some if not t[4] and not t[5]]; k, cut, least, d, o, bad = max(fine, key=lambda t: (value(t[3]), -sum(x[1] for x in t[3]))) if fine else min(some, key=lambda t: (t[4], -value(t[3])))
    print(f"\n{'CHOSEN' if fine else 'NONE ALLOWED, the closest'}: {k}, from {cut}, logit {least}"); base = [t for t in tried if t[0] == "sentence" and not t[4] and not t[5]]; b = max(base, key=lambda t: value(t[3])) if base else None
    print("the best the sentence alone does on this half:", b and (b[1], b[2], value(b[3]))); tabled(pick, d, [play(r, "sentence", cut, least) for r in pick])
    print("\n== THE OTHER HALF, once =="); d = [play(r, k, cut, least) for r in look]; e = [play(r, "sentence", cut, least) for r in look]; tabled(look, d, e); by = collections.defaultdict(list)
    for r, x in zip(look, d): by[r["set"]].append((r, x))
    worse = [key for key, v in by.items() if ends(span([x for _, x in v], [r for r, _ in v], 1))[0] > 0 or ends(span([x for _, x in v], [r for r, _ in v], 0))[1] < 0]; lo, _ = ends(span(d, look, 0))
    print(f"\nsuccess: right surely up {lo > 0} | sets surely worse {worse or 'none'} | worth more than the sentence {value(d):+.1f} to {value(e):+.1f}: {value(d) > value(e)} | allowed on the picking half {bool(fine)}")


if __name__ == "__main__": main(*sys.argv[2:])
