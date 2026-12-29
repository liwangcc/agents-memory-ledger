"""Limits picked anew for one weight, by PICK.md (section B): net on the pick half with the judged labels. python pick2.py <e0|mlp-e2|...> <starts: 13 or more> <out.json>; python pick2.py look <e0|mlp-e2> <rule.json>: the look half, once.
Another weight's readings: a folder of that name under the plan's root and its knots in KNOTS_<name>.json here; without that file its readings are taken as they are."""
import math, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import *
import grid
from pick_hard import STARTS, halves
from retune import packed, quick, ready
STRICT = os.environ.get("MORE") == "2"  # what nobody has judged counts as wrong
MOVE = 2  # what moving one limit has to bring in net
def knots_of(name): p = N / f"KNOTS_{name}.json"; return KNOTS if name == "mlp-e2" else json.loads(p.read_text()) if p.exists() else None
def side(plan):
    """{(set, message): 'pick' or 'look'}: the older sets by pick_hard.halves, the newer by the banks named in the plan."""
    h = halves(plan); out = {}
    for s, x in plan["sets"].items():
        for st in json.loads(Path(x["path"]).read_text(encoding="utf-8"))[x["name"]]:
            for m in st["messages"]:
                k = (NAME.get(s, s), m["id"])
                if x["kind"] == "old": out[k] = "look" if h[s, m["id"]] else "pick"
                else: b = st["store"][-2:]; out[k] = "pick" if b in x["pick"] else "look" if b in x["look"] else None
    return out
class Half:
    """The messages of one half under one weight, ready to be scored under any limits against main as replayed."""
    def __init__(self, name, part):
        where = side(PLAN); score = judged(); was = records("e0"); now = was if name == "e0" else records(name, knots_of(name)); self.rows = []; self.keys = []; sets = {}; groups = {}
        say = {2: 1, 1: 0, 0: -1}
        for k in was:
            if k not in now or where.get(k) != part: continue
            m, _ = M[k]; v = {f: say[x] for f, x in score.get(k, {}).items()}; v.update({f: 1 if x in ("yes", "ctx") else -1 if x in ("no", "trap") else 0 for f, x in l.marks(m).items()}); g0 = rp.given(was[k], acts=True)
            self.rows.append((packed(now[k]), v, sum(v.get(f, 0) > 0 for f in g0), sum(v.get(f, 0) < 0 for f in g0))); self.keys.append(k); sets.setdefault(k[0], []).append(len(self.rows) - 1); groups.setdefault((k[0], m.get("group") or m["id"]), []).append(len(self.rows) - 1)
        gid = np.empty(len(self.rows), int); setof = []
        for n, (g, ix) in enumerate(groups.items()): gid[ix] = n; setof.append(g[0])
        self.gid, self.n, self.sets, self.setof = gid, len(groups), sets, np.array(setof); self.bare = 0
        self.still = {}
    def settle(self):
        rules = [ready(r) for r in [grid.LOOSEST, grid.START, *({**grid.START, k: v} for k in grid.GRID for v in grid.GRID[k]), *({**grid.LOOSEST, k: v} for k in grid.GRID for v in grid.GRID[k]), *grid.drawn(300, 77)]]; none = np.empty((len(self.rows), 3)); loose = []
        for i, (p, v, r0, w0) in enumerate(self.rows):
            first = set(quick(p, rules[0]))
            if all(set(quick(p, o)) == first for o in rules[1:]): self.still[i] = first
        print(f"   {len(self.still)} of {len(self.rows)} messages get the same facts under all of {len(rules)} rules", flush=True) if os.environ.get("TELL") else None
    def packs(self, rule):
        """The packed records under other weights of "the closest" and "a word in common" than the product's (rule: near, words)."""
        key = rule.get("near", 2.3547), rule.get("words", .5578)
        if key == (2.3547, .5578): return [r[0] for r in self.rows]
        self.other = getattr(self, "other", {})
        if key not in self.other:
            two = lambda some: [(*x[:6], key[1] * x[2] + key[0] * (x[1] == 0) - 2.1772) for x in some]
            self.other[key] = [(two(p[0]), two(p[1]), two(p[2]), p[3], two(p[4]), p[5], p[6]) for p, *_ in self.rows]
        return self.other[key]
    def tell(self, rule):
        o = ready(rule); d = np.empty((len(self.rows), 3)); own = rule.get("near", 2.3547) == 2.3547 and rule.get("words", .5578) == .5578; packs = self.packs(rule)
        for i, (p, v, r0, w0) in enumerate(self.rows):
            g = self.still[i] if own and i in self.still else quick(packs[i], o); r = w = 0
            for f in g:
                x = v.get(f)
                if x is None: self.bare += 1; w += STRICT
                elif x > 0: r += 1
                elif x < 0: w += 1
            d[i] = r - r0, w - w0, (r > 0) - (r0 > 0)
        return d
    def span(self, x, only=None, n=2000):
        """95% interval of a sum, groups drawn again; *only*: of one set."""
        v = np.bincount(self.gid, x, self.n); v = v if only is None else v[self.setof == only]; rng = np.random.default_rng(0); s = np.sort((rng.multinomial(len(v), np.full(len(v), 1 / len(v)), n) @ v)); return s[n // 40], s[-n // 40 - 1]
    def worth(self, rule):
        """(bounds broken, net): right facts of no set surely fewer; the messages with a right fact not surely fewer."""
        d = self.tell(rule); bad = sum(self.span(d[:, 0], s)[1] < 0 for s, ix in self.sets.items() if d[ix, 0].sum() < 0); bad += d[:, 2].sum() < 0 and self.span(d[:, 2])[1] < 0; return int(bad), float(d[:, 0].sum() - d[:, 1].sum())
def better(a, b, by=0): return a[0] < b[0] or a[0] == b[0] and a[1] >= b[1] + by
H = None
MORE = {"1": dict(near=[1.2, 1.6, 2.0, 2.3547, 2.7], words=[0., .28, .5578, .84]), "2": dict(near=[1.0, 1.3, 1.6, 1.9, 2.3547], words=[0., .28, .5578])}.get(os.environ.get("MORE"), {})  # ITER.md, 1 and 2
if MORE: grid.START.update(near=2.3547, words=.5578)
if os.environ.get("MORE") == "2": grid.GRID.update(less=[-1.5, -1.25, -1., -.75, -.5, -.25, 0., .25, .5, 1., 1.5], cut=[.07, .085, .1, .12, .15, .2, .25, .3], piece=[.25, .3, .35, .4, .45, .5, .6], after=[.3, .35, .4, .45, .5, .6, .7], two=[.4, .5, .6, .7, .8], beside=[.75, .8, .85, .9, .95], sure=[1., 1.5, 2., 2.5, 3., 4.], low=[-6., -5., -4., -3., -2., -1., 0.])
def _begin(name, part): global H; H = Half(name, part); H.settle()
def _climb(start):
    rule = {**grid.START, **start}; tried = {}
    def value(r):
        k = tuple(r.values())
        if k not in tried: tried[k] = H.worth(r)
        return tried[k]
    here = value(rule); moved = True
    while moved:
        moved = False
        for name in ("less", *MORE, "cut", "piece", "after", "act", "sure", "low", "far", "two", "beside", "less"):
            for v in MORE.get(name) or grid.GRID[name]:
                if v != rule[name] and better(new := value({**rule, name: v}), here, MOVE): rule[name], here, moved = v, new, True
    return rule, here
def back(h, rule, here):
    """A limit that brings less than MOVE goes back to main's."""
    for name in grid.START:
        if rule[name] != grid.START[name] and (new := h.worth({**rule, name: grid.START[name]}))[0] <= here[0] and new[1] > here[1] - MOVE: rule = {**rule, name: grid.START[name]}; here = new
    return rule, here
def tellall(h, rule):
    d = h.tell(rule); f = lambda x, s=None: "(%+d..%+d)" % h.span(x, s); net = d[:, 0] - d[:, 1]
    print(f"   {len(d)} messages: right {d[:, 0].sum():+.0f} {f(d[:, 0])}, wrong {d[:, 1].sum():+.0f} {f(d[:, 1])}, NET {net.sum():+.0f} {f(net)}, messages with a right fact +{(d[:, 2] > 0).sum()} -{(d[:, 2] < 0).sum()} {f(d[:, 2])}")
    for g, some in (("LoCoMo", LOCOMO), ("other older", OLDER), ("newer", l.NEW)): ix = [i for i, k in enumerate(h.keys) if k[0] in some]; print(f"      {g:12s} {len(ix)}: right {d[ix, 0].sum():+.0f}, wrong {d[ix, 1].sum():+.0f}, net {net[ix].sum():+.0f}")
    print("      net by set:", {s: f"{net[ix].sum():+.0f}" for s, ix in h.sets.items()}, "| right by set:", {s: f"{d[ix, 0].sum():+.0f}" for s, ix in h.sets.items()}, "| facts nobody judged met:", h.bare); return net
def pick(name, many, out):
    began = time.time(); starts = [dict(s) for s in STARTS] + ([{k: v for k, v in r.items()} for r in grid.drawn(int(many) - 13, 20261228)] if int(many) > 13 else [])
    starts = [{k: (v if k != "less" else min(max(v, -.5), 3.)) for k, v in s.items()} for s in starts] + ([{x: y for x, y in RULE.items()} | {"far": tuple(RULE["far"])}] if name != "e0" else [])
    if os.environ.get("ALSO"): r = json.load(open(os.environ["ALSO"])); starts.append({**r, "far": tuple(r["far"])})  # what a round before found
    with ProcessPoolExecutor(int(os.environ.get("PROCS", 8)), initializer=_begin, initargs=(name, "pick")) as pool: found = list(pool.map(_climb, starts))
    best = found[0]
    for x in found[1:]:
        if better(x[1], best[1], 1): best = x
    h = Half(name, "pick"); rule, here = back(h, *best); moved = {k: v for k, v in rule.items() if v != grid.START[k]}; ends = sorted((v[1] for _, v in found if v[0] == 0), reverse=True)
    print(f"{name}, {len(starts)} starts, {time.time() - began:.0f} s: bounds broken {here[0]}, net on the pick half {here[1]:+.0f}, moved {moved} | the ends that hold: {len(ends)}, best {ends[:5]}, middle {ends[len(ends) // 2] if ends else None}"); tellall(h, rule); json.dump(rule, open(out, "w"))
def look(name, path): rule = json.load(open(path)); rule["far"] = tuple(rule["far"]); h = Half(name, "look"); print("LOOK", name, {k: v for k, v in rule.items() if v != grid.START[k]}); tellall(h, rule)
if __name__ == "__main__": look(*sys.argv[2:]) if sys.argv[1] == "look" else pick(*sys.argv[1:])
