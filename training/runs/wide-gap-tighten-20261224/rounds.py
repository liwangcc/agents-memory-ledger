"""What a second round adds to a wide recall, from readings of everything any of the rounds would read (INT8 2B, strict, one pass).
    python rounds.py <sets.json> <dense.json> <picks.npz> <picks.json> <readings.npz> [readings.npz ...]
sets, dense and the readings are made in ../speed-20261223; picks: each fact's closest facts and what widen.py chooses (work/picks.py there).
hit: a fact of the evidence shown; all: all of it; others: facts shown that are not in it; none: facts shown for the questions without evidence.
The noise is others and none together, its 95% interval over whole libraries drawn again; p: the sign test of the questions won and lost."""
import json, math, random, sys
from pathlib import Path
import numpy as np

BEST, FADE, GAP, FLOOR = 3, .02, 3.0, -2.5


def shown(read, gap=GAP, floor=FLOOR, wider=0.0, step=0.0, cap=5):
    order, out = sorted(read, key=lambda f: (-read[f], f)), []
    for f in order:
        if len(out) >= cap or read[f] < floor or (out and read[f] < read[out[0]] - (gap + wider * (read[out[0]] - 4) - step * (len(out) - 1.5))): break
        out.append(f)
    return out


def beside(read, near, count, best=BEST, fade=FADE):
    """managed_server._beside over the 48 closest facts kept of each"""
    index, cosine = near; top = sorted(read, key=lambda f: (-read[f], f))[:best]; score = {}
    for f in top:
        for j, c in zip(index[f], cosine[f]):
            if j not in read: score[j] = max(score.get(j, -9.0), float(c) - fade * (read[top[0]] - read[f]))
    return sorted(score, key=lambda j: -score[j])[:count]


def load(sets, dense, picks_npz, picks_json, readings):
    sets, dense, near, picks, read = json.loads(Path(sets).read_text(encoding="utf-8")), json.loads(Path(dense).read_text()), np.load(picks_npz), json.loads(Path(picks_json).read_text()), {}
    extra = json.loads(Path(picks_json).with_name("extra.json").read_text())
    for p in readings: read |= dict(np.load(p))
    out = {}
    for name in ("locomo", "long"):
        rows = []
        for s in sets[name]:
            ids = list(s["facts"]); at = {f: i for i, f in enumerate(ids)}; table = near[f"{name}|{s['store']}|i"], near[f"{name}|{s['store']}|c"]
            for q in s["questions"]:
                z = read.get(f"strict|{q['key']}")
                if z is None: continue
                known = dict(zip([at[f] for f in q["ids"]] + extra[f"{name}|{q['key']}"], (z[:, 1] - z[:, 0]).tolist(), strict=True)); far = [at[f] for f in dense[f"{name}|{q['key']}"]]; pool = [at[f] for f in q["ids"]]
                if name == "long":  # read 60 deep then; the product takes 7% of the store and what the words brought
                    place = {f: n for n, f in enumerate(far)}; pool = [f for f in pool if not max(10, min(40, round(.07 * len(ids)))) <= place.get(f, 999) < 60]
                rows.append(dict(key=q["key"], store=s["store"], gold={at[g] for g in q["gold"] or ()}, known=known, pool=pool, far=far, near=table, widen=[at[f] for f in picks[f"{name}|{q['key']}"]]))
        out[name] = rows
    return out


def lay(r, neighbours=0, widen=False, closest=0, rule={}, best=BEST, fade=FADE, after=None):
    """what is shown, how many facts were read, and how many of those have no reading here. after: the first round's facts stand, those of
    the second only fill the places left, within so many logits of the first round's best"""
    pool = list(r["pool"]) + [f for f in r["far"] if f not in r["pool"]][:closest]; read = {f: r["known"][f] for f in pool if f in r["known"]}; lacking = len(pool) - len(read)
    more = beside(read, r["near"], neighbours, best, fade) if neighbours else []
    if widen: more += [f for f in r["widen"] if f not in read and f not in more]
    lacking += sum(f not in r["known"] for f in more); full = read | {f: r["known"][f] for f in more if f in r["known"]}
    if after is None: return shown(full, **rule), len(pool) + len(more), lacking
    out = shown(read, **rule); top = max(read.values(), default=0)
    out += [f for f in sorted((f for f in more if f in full and full[f] >= max(FLOOR, top - after)), key=lambda f: (-full[f], f))][:max(0, 5 - len(out))]
    return out, len(pool) + len(more), lacking


def measure(rows, **how):
    out = []
    for r in rows:
        got, n, lacking = lay(r, **how); got = set(got); g = r["gold"]; out.append((bool(got & g), g <= got, len(got - g), n, lacking) if g else (None, None, len(got), n, lacking))
    return out


def tell(title, rows, a, base=None):
    asked = [i for i, r in enumerate(rows) if r["gold"]]; none = [i for i, r in enumerate(rows) if not r["gold"]]; n = len(rows)
    text = f"{title:42s} read {sum(x[3] for x in a) / n:5.1f} (no reading {sum(x[4] for x in a) / n:.2f}) hit {sum(a[i][0] for i in asked):5d}/{len(asked)} all {sum(a[i][1] for i in asked):5d} others {sum(a[i][2] for i in asked):5d} none {sum(a[i][2] for i in none):5d}/{len(none)}"
    if base:
        win, lose = (sum(x[i][0] and not y[i][0] for i in asked) for x, y in ((a, base), (base, a))); w = win + lose; p = min(1, 2 * sum(math.comb(w, i) for i in range(min(win, lose) + 1)) / 2 ** w)
        wa, la = (sum(x[i][1] and not y[i][1] for i in asked) for x, y in ((a, base), (base, a))); wl = wa + la; pa = min(1, 2 * sum(math.comb(wl, i) for i in range(min(wa, la) + 1)) / 2 ** wl)
        by = {}
        for i, r in enumerate(rows): by.setdefault(r["store"], []).append(a[i][2] - base[i][2])
        rng, keys = random.Random(0), list(by); boot = sorted(sum(sum(by[k]) for k in rng.choices(keys, k=len(keys))) for _ in range(2000)); total = sum(x[2] for x in base)
        text += f" | hit +{win} -{lose} p {p:.3f}, all +{wa} -{la} p {pa:.3f}, noise {sum(map(sum, by.values())):+d} ({100 * sum(map(sum, by.values())) / total:+.1f}%, {boot[50]:+d} to {boot[1949]:+d})"
    print(text)


SLOPE = dict(gap=3.5, wider=.1, step=.5)  # wide-gap-20261223
WAYS = {"8 beside the best 3": dict(neighbours=8), "4 beside": dict(neighbours=4), "12 beside": dict(neighbours=12), "16 beside": dict(neighbours=16), "8 beside the best 1": dict(neighbours=8, best=1), "8 beside the best 2": dict(neighbours=8, best=2),
        "8 beside the best 5": dict(neighbours=8, best=5), "8 beside, no fade": dict(neighbours=8, fade=0), "widen.py": dict(widen=True), "8 beside, only added": dict(neighbours=8, after=3), "8 beside, only added within 2": dict(neighbours=8, after=2), "8 beside, only added within 1": dict(neighbours=8, after=1), "16 beside, only added within 2": dict(neighbours=16, after=2), "widen.py, only added": dict(widen=True, after=3), "8 beside and widen.py": dict(neighbours=8, widen=True), "8 closest more": dict(closest=8), "16 closest more": dict(closest=16),
        "8 closest more, 8 beside": dict(closest=8, neighbours=8), "slope alone": dict(rule=SLOPE), "8 beside, slope": dict(neighbours=8, rule=SLOPE), "12 beside, slope": dict(neighbours=12, rule=SLOPE), "8 beside, widen.py, slope": dict(neighbours=8, widen=True, rule=SLOPE)}
if __name__ == "__main__":
    for name, rows in load(*sys.argv[1:5], sys.argv[5:]).items():
        if not rows: continue
        for part, some in {"": rows, **({"zh": [r for r in rows if r["store"].startswith("zh")], "en": [r for r in rows if r["store"].startswith("en")]} if name == "long" else {})}.items():
            base = measure(some); print(f"== {name} {part}: {len(some)} questions"); tell("the pool as it is", some, base)
            for title, how in WAYS.items(): tell(title, some, measure(some, **how), base)
