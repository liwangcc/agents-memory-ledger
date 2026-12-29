"""Give at least 1 or 3, or let the fact that reads best pass a lower bar: on candidate 1 as replayed, dev sets, both halves told apart. Nothing is picked here.
A fact that nobody judged is told apart ("?"). python atleast.py"""
import os, sys
sys.argv = sys.argv[:1]; os.environ["LINE"] = "60"; os.environ["MORE"] = "2"; sys.stdout.reconfigure(encoding="utf-8")
import pick2; from pick2 import *
RULEL = json.load(open("rule-mlp-line.json")); RULEL["far"] = tuple(RULEL["far"]); rec = records("mlp-e2", KNOTS); o = ready(RULEL)
rows = []
for part in ("pick", "look"):
    h = Half("mlp-e2", part); packs = h.packs(RULEL)
    for i, k in enumerate(h.keys):
        g = list(h.short[i] if i in h.short else quick(packs[i], o)); best = {}
        for y in rec[k]["reads"]:
            if y[0] in ("whole", "piece", "two", "after") and y[6] is not None and y[6] > best.get(y[2], -99): best[y[2]] = y[6]
        order = [f for f, s in sorted(best.items(), key=lambda x: -x[1])]
        rows.append(dict(k=k, part=part, short=i in h.short, g=g, best=best, order=order, v=h.rows[i][1], grp="LoCoMo" if k[0] in LOCOMO else "newer" if k[0] in l.NEW else "older", group=(k[0], M[k][0].get("group") or k[1])))
def atleast(n, floor=-99): return lambda r: [f for f in [f for f in r["order"] if f not in r["g"]] if r["best"][f] >= floor][:max(0, n - len(r["g"]))]
def first(floor): return lambda r: [f for f in r["order"][:1] if f not in r["g"] and r["best"][f] >= floor]
def tell(name, some, add):
    R = W = Q = MR = 0; d = []; msgs = 0
    for r in some:
        new = add(r); v = r["v"]; a = sum(v.get(f, 9) == 1 for f in new); b = sum(v.get(f, 9) == -1 for f in new); q = sum(f not in v for f in new); R += a; W += b; Q += q; msgs += bool(new); d.append(a - b)
        MR += a > 0 and not any(r["v"].get(f, 0) == 1 for f in r["g"])
    print(f"   {name:34s} touches {msgs:4d} | right +{R:<4d} wrong +{W:<4d} ? +{Q:<4d} | net {R - W:+5d} {rp.interval(d, [r['group'] for r in some]):16s} if ? is wrong {R - W - Q:+5d} | messages with a right fact +{MR}")
print(len(rows), "messages; empty now", sum(not r["g"] for r in rows), "of them with nothing needed", sum(not r["g"] and not any(x == 1 for x in r["v"].values()) for r in rows), "| nothing read", sum(not r["order"] for r in rows))
WAYS = [("at least 1", atleast(1)), ("at least 3", atleast(3))] + [(f"at least 1, reading {t:+}", atleast(1, t)) for t in (0, -1, -2, -3, -4)] + [(f"best one passes at {t:+}", first(t)) for t in (0, -1, -2, -3)]
for title, has in (("all", lambda r: 1), ("newer", lambda r: r["grp"] == "newer"), ("older", lambda r: r["grp"] == "older"), ("LoCoMo", lambda r: r["grp"] == "LoCoMo"), ("half never picked on", lambda r: r["part"] == "look")):
    some = [r for r in rows if has(r)]; now = [sum(sum(r["v"].get(f, 0) == x for f in r["g"]) for r in some) for x in (1, -1)]
    print(f"== {title}: {len(some)} messages, now right {now[0]} wrong {now[1]}, needed {sum(x == 1 for r in some for x in r['v'].values())}")
    for name, add in WAYS: tell(name, some, add)
