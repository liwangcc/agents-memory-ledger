"""Whether asking again while the agent acts finds what the message missed: rules over read_acts.py's records.

    python rules.py <sets.json> <set> <record of what the product gave> <read_acts' record> [brief]

What the product gave for the message itself is held; an act may add facts it has not given, at most two a turn, best read first. Beside each rule, as many
facts taken by the message's own reading of its 20 closest: what a lower bar would have given without any act. Right is labelled yes or ctx, wrong no."""
import json, math, random, sys
from pathlib import Path


def load(path): return {r["id"]: r for r in map(json.loads, Path(path).read_text(encoding="utf-8").splitlines())}


def interval(d, groups, n=2000):
    by = {}
    for x, g in zip(d, groups): by[g] = by.get(g, 0) + x
    v = list(by.values()); rng = random.Random(0); s = sorted(sum(rng.choices(v, k=len(v))) for _ in range(n)); return f"({s[n // 40]:+d} to {s[-n // 40 - 1]:+d})"


def tell(m, some):
    lab = m.get("labels"); return sum(f in m["right"] for f in some), sum(f not in m["right"] and (lab is None or lab.get(f) == "no") for f in some), sum(lab is not None and f not in lab and f not in m["right"] for f in some)


def added(row, held, by="act", close=5, bar=-2.0, most=2, acts=3, doing=False, turn=True):
    """The facts one turn's acts add to the *held* ones, act after act. *by*: whose closest are read, the act's or the message's and the act's as one text
    (among those not held); *turn*: *most* of the whole turn, or of each act."""
    out = []
    for a in [a for a in row["acts"] if not doing or a["tool"] not in ("read_file", "search", "web_search")][:acts]:
        some = sorted((x for x in a["after"] if x[0] not in held), key=lambda x: x[1 if by == "act" else 2])[:close]
        good = sorted((x for x in some if x[4] >= bar and x[0] not in out), key=lambda x: -x[4]); out += [x[0] for x in good[:most - len(out) if turn else most]]
    return out


def main(sets, name, gave, acts, brief=""):
    ms = {m["id"]: m for s in json.loads(Path(sets).read_text(encoding="utf-8"))[name] for m in s["messages"] if not m.get("skip")}; gave, acts = load(gave), load(acts); ids = [i for i in ms if i in gave and i in acts]
    held = {i: set(gave[i]["given"]) for i in ids}; miss = {i: set(ms[i]["right"]) - held[i] for i in ids}; some = [i for i in ids if acts[i]["acts"]]; g = [ms[i].get("group") or i for i in ids]; n0 = [tell(ms[i], held[i]) for i in ids]
    print(f"{name}: {len(ids)} messages, {len(some)} with acts ({sum(len(acts[i]['acts']) for i in ids)}); needed {sum(len(ms[i]['right']) for i in ids)}, given right {sum(x[0] for x in n0)} wrong {sum(x[1] for x in n0)}, missing {sum(map(len, miss.values()))}, of them with acts {sum(len(miss[i]) for i in some)}")
    if not brief:
        for k in (1, 3, 5): print(f"  missing ones among the {k} closest to an act: {sum(f in {x for a in acts[i]['acts'] for x in a['order'][:k]} for i in ids for f in miss[i])}; among the message's own 5 closest: {sum(f in acts[i]['order'][:5] for i in ids for f in miss[i])}, 10: {sum(f in acts[i]['order'][:10] for i in ids for f in miss[i])}")
    rules = [dict(by=w, bar=b) for w in ("act", "both") for b in (-4, -3, -2, -1, 0, 1)] + [dict(by=w, close=c) for w in ("act", "both") for c in (1, 2, 3)] + [dict(by="both", most=n) for n in (1, 3)] + [dict(by="both", acts=n) for n in (1, 2)] + [dict(by="both", doing=True), dict(by="both", most=1, turn=False)]
    for rule in rules if not brief else [dict(by="both", bar=b, close=c) for c in (3, 5) for b in (-3, -2, -1, 0)]:
        add = {i: added(acts[i], held[i], **rule) for i in ids}; t = [tell(ms[i], add[i]) for i in ids]; n = sum(map(len, add.values())); pool = sorted(((s, i, f) for i in ids for f, rank, w, s in acts[i]["own"] if f not in held[i]), reverse=True)[:n]; same = {}
        for _, i, f in pool: same.setdefault(i, []).append(f)
        c = [tell(ms[i], same[i]) for i in same]
        print(f"  {', '.join(f'{k} {v}' for k, v in rule.items()):30s} adds {n:3d}: right {sum(x[0] for x in t)} {interval([x[0] for x in t], g)} wrong {sum(x[1] for x in t)} {interval([x[1] for x in t], g)} not known {sum(x[2] for x in t)} | as many by the message alone: right {sum(x[0] for x in c)} wrong {sum(x[1] for x in c)} not known {sum(x[2] for x in c)}")


if __name__ == "__main__": main(*sys.argv[1:])
