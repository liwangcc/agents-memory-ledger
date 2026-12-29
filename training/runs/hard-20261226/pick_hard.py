"""Which epoch of which recipe, and under which limits, by PICK.md, which was written before any of their readings. Readings recorded by record.py, read again by reread.py.
    python pick_hard.py <plan.json> <name> ...            "e0" is the shipped adapter: named, its own limits are picked anew by the same rule, the control
plan.json: {"root": folder of the records, "sets": {set: {"kind": "new"|"old", "path": sets.json, "name": set in it, "records": [...], "pick": [banks], "look": [banks]}}, "scale": {name: file of rescale.py}}; an old set has no banks: its
messages are halved so that no fact stands in both halves. LOOK=1: the other half, once, for what was taken (and for the control). BOTH=1: picked on both halves together, once the other half has been looked at (PICK.md). LAST=<plan of sets nobody has looked at>: those too, for the same two.
From main's limits, and from the same limits with other values of 'less', and from a few drawn by lot (the same for every name): one limit after another over GRID, till none is worth moving.
'less' is taken from every reading. Climbed from main's limits alone, 20261224's adapters came out .04 to .07 short of what other starts found, and the shipped one .00."""
import json, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

PART = "both" if os.environ.get("BOTH") == "1" else "pick"
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent / "push-context-20261224")]
from replay import given, interval, load, messages, tell
from rescale import put
from retune import packed, quick, ready

START = dict(less=0.0, lam=0, act=0.0, after=.40, piece=.40, two=.50, beside=.90, cut=.10, sure=3.0, low=-4.0, far=(8.0, 5.0))  # main, 8a05142
GRID = dict(less=[x / 4 for x in range(-12, 41)], act=[-.5, 0., .5, 1., 1.5], after=[.3, .35, .4, .45, .5, .6], piece=[.3, .35, .4, .45, .5, .6], two=[.4, .5, .6, .7], beside=[.8, .85, .9, .95], cut=[.07, .085, .1, .12, .15, .2], sure=[2., 2.5, 3., 4.], low=[-6., -5., -4., -3., -2., -1.], far=[(6., 4.), (7., 4.5), (8., 5.), (10., 6.)])


STARTS = [{}, *({"less": x} for x in (1.5, 3., 4.5, 6., 7.5, 9.)), *({k: rng.choice(v) for k, v in GRID.items()} for rng in [random.Random(20261226)] for _ in range(6))]


def halves(plan):
    """{(set, message): 0 or 1} of the old sets: messages that need the same fact, in whatever set, stay together."""
    up, texts = {}, {}
    def top(x):
        while up.setdefault(x, x) != x: x = up[x]
        return x
    for key, s in plan["sets"].items():
        if s["kind"] != "old": continue
        for store in json.loads(Path(s["path"]).read_text(encoding="utf-8"))[s["name"]]:
            for m in store["messages"]:
                me = (key, m["id"]); texts[me] = top(me)
                for f in m["right"]: up[top(me)] = top(store["facts"][f][1])
    return {me: int(sha256(str(top(me)).encode()).hexdigest(), 16) % 2 for me in texts}


def sets_of(plan, name, part):
    if part == "both": a, b = sets_of(plan, name, "pick"), sets_of(plan, name, "look"); return {k: a.get(k, []) + b.get(k, []) for k in {**a, **b}}
    root, out, side = Path(plan["root"]), {}, halves(plan); scale = {n: json.loads(Path(p).read_text()) for n, p in plan.get("scale", {}).items()}
    for key, s in plan["sets"].items():
        was, now = ({k: v for r in s["records"] for k, v in load(str(root / e / f"{r}.jsonl")).items()} for e in ("e0", name)); some = []; knots = scale.get(name)
        for x in now.values() if knots else ():
            for y in x["reads"]: y[6] = y[6] if y[6] is None else put(knots, y[6])
        for m in messages(s["path"], s["name"]):
            if m["id"] not in was or m["id"] not in now or was[m["id"]]["degraded"]: continue
            if (m["store"][-2:] not in s[part]) if s["kind"] == "new" else (side[key, m["id"]] != (part == "look")): continue
            some.append((m, packed(now[m["id"]]), tell(m, given(was[m["id"]], acts=True))))
        out[s["kind"], key] = some
    return out


def score(sets, rule):
    o, out = ready(rule), {}
    for k, v in sets.items(): d = [(x[0] - was[0], x[1] - was[1]) for m, pack, was in v for x in [tell(m, quick(pack, o))]]; out[k] = (sum(a for a, _ in d), sum(b for _, b in d), sum(len(m["right"]) for m, _, _ in v), d)
    return out


def worth(found):
    over = sum(max(0, -r - max(1, .005 * n)) + max(0, w - max(1, .03 * n)) for r, w, n, _ in found.values()); gain = lambda kind: (lambda some: sum(r - .5 * w for r, w, *_ in some) / max(1, sum(n for _, _, n, _ in some)))([v for (k, _), v in found.items() if k == kind])
    return -over if over else 3 * gain("new") + gain("old"), over


def better(a, b, by=0.): return (a[1] == 0, a[0]) > (b[1] == 0, b[0] + (by if a[1] == b[1] == 0 else 0))  # what is allowed before what is not; then what it is worth


def climb(sets, start):
    rule, tried = {**START, **start}, {}
    def value(r):
        key = tuple(r.values())
        if key not in tried: tried[key] = worth(score(sets, r))
        return tried[key]
    here = value(rule); moved = True
    while moved:
        moved = False
        for name in ("less", "cut", "piece", "after", "act", "sure", "low", "far", "two", "beside", "less"):
            for v in GRID[name]:
                if better(new := value({**rule, name: v}), here, .004): rule[name], here, moved = v, new, True
    return rule, here


def _climb(a): return climb(sets_of(*a[0]), a[1])
def pick(plan, name):
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool: found = list(pool.map(_climb, [((plan, name, PART), s) for s in STARTS]))
    best = found[0]
    for x in found[1:]:
        if better(x[1], best[1], .004): best = x
    print(f"   {len(found)} starts, worth", [None if over else round(v, 3) for _, (v, over) in found]); return best


def held(plan, name, rule):
    """BOTH=1: the rule picked on both halves, on each by itself: right on the new sets may be surely less on neither, nor wrong on the old ones surely more."""
    ok = True
    for part in ("pick", "look"):
        sets = sets_of(plan, name, part); found = score(sets, rule)
        for kind, i, sign, what in (("new", 0, 1, "right"), ("old", 1, -1, "wrong")):
            rows = [(x[i], m.get("group") or m["id"]) for k in found if k[0] == kind for x, (m, *_) in zip(found[k][3], sets[k])]
            if rows: t = interval([v for v, _ in rows], [g for _, g in rows]); lo, hi = (int(v) for v in t[1:-1].split(" to ")); bad = hi < 0 if sign > 0 else lo > 0; ok &= not bad; print(f"   the {part} half: {kind}, {what} {sum(v for v, _ in rows):+d} {t}{' NOT HELD' if bad else ''}")
    return ok


def show(sets, found):
    for (kind, name), (r, w, n, d) in found.items():
        base = [x[2] for x in sets[kind, name]]; g = [m.get("group") or m["id"] for m, _, _ in sets[kind, name]]; print(f"   {kind} {name:8s} {len(base):4d} messages, needed {n:4d}: right {sum(b[0] for b in base)} {r:+d} {interval([x for x, _ in d], g)}, wrong {sum(b[1] for b in base)} {w:+d} {interval([y for _, y in d], g)}")
    for kind in ("new", "old"):
        rows = [(x, m.get("group") or m["id"], was) for k in found if k[0] == kind for x, (m, _, was) in zip(found[k][3], sets[k])]
        if rows: print(f"   {kind}, together: right {sum(b[0] for *_, b in rows)} {sum(x[0] for x, *_ in rows):+d} {interval([x[0] for x, *_ in rows], [g for _, g, _ in rows])}, wrong {sum(b[1] for *_, b in rows)} {sum(x[1] for x, *_ in rows):+d} {interval([x[1] for x, *_ in rows], [g for _, g, _ in rows])}")


def main(plan, *names):
    plan = json.loads(Path(plan).read_text(encoding="utf-8")); best, control = None, None
    for name in names:
        began = time.time(); sets = sets_of(plan, name, PART); rule, (value, over) = pick(plan, name); moved = {k: v for k, v in rule.items() if v != START[k]}
        print(f"{name}: {'worth ' + format(value, '.3f') if not over else f'NOT ALLOWED by {over:.1f}'}, moved {moved}, {time.time() - began:.0f} s"); show(sets, score(sets, rule)); print(f"   as main's limits stand:", {k[1]: (r, w) for k, (r, w, _, _) in score(sets, START).items()}, flush=True)
        if name == "e0": control = (value, name, rule)
        elif PART == "both" and not over and not held(plan, name, rule): print("   not held on one half: out")
        elif not over and (best is None or value > best[0] + .004): best = (value, name, rule)
    print("TAKEN", best, "| control", control, "|", "" if not (best and control) else "beats the control" if best[0] > control[0] + .004 else "DOES NOT BEAT the shipped adapter under limits picked the same way")
    if os.environ.get("LOOK") == "1":
        for x in filter(None, (best, control)): sets = sets_of(plan, x[1], "look"); print("LOOKED AT", x[1], x[2]); show(sets, score(sets, x[2]))
    if os.environ.get("LAST"):
        for x in filter(None, (best, control)): sets = sets_of({**json.loads(Path(os.environ["LAST"]).read_text(encoding="utf-8")), "scale": plan.get("scale", {})}, x[1], "look"); print("THE LAST EXAM", x[1], x[2]); show(sets, score(sets, x[2]))


if __name__ == "__main__": main(*sys.argv[1:])
