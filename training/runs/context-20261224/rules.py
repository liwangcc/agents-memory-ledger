"""What the push path would give with each way of reading the agent's last words, over readings recorded by ways.py. Counts only, no text.
    python rules.py <sets.json> <recorded.jsonl> [<sets.json> <recorded.jsonl> ...]
A message's facts are labelled yes (the message alone asks for it), ctx (only with what came before), no and trap (alone it would be given,
in context it should not); a fact of another topic has no label and is counted apart. now: the shipped adapter reads the message alone."""
import json, math, sys
from pathlib import Path

import numpy as np

STRICT, WORDS, CLOSEST, BIAS, SURE = 0.5502, 0.5578, 2.3547, -2.1772, 3.0  # judged_recall.py; SURE: OVER_NAMES
def chance(s, words, closest): return 1 / (1 + math.exp(-(STRICT * s + WORDS * words + CLOSEST * closest + BIAS)))


def whole(r, way, cut=.10, reader="adapter", nearest=5, names="own", shift=0.0):
    """{fact: probability} of what one reading of the message lets through; names: whose words the name check reads ("m": the message's)"""
    w, m, out = r["ways"][way], r["ways"]["m"], {}
    if not r["ask"] and way == "m": return {f: p for f, p in ((f, chance(w[reader][i], f in r["words"], w["rank"][i] == 0)) for i, f in enumerate(r["facts"]) if f in r["base"]) if p >= cut}
    for i, f in enumerate(r["facts"]):
        s = w[reader][i] - shift; fits = (w if names == "own" else m)["fits"][i] or s >= SURE
        if not (f in r["base"] or (w["rank"][i] < nearest and fits)): continue
        p = chance(s, f in r["words"] if way == "m" else m["words"][i], w["rank"][i] == 0)
        if p >= cut: out[f] = p
    return out


def pieces(r, given, cut=.40):
    best = {}
    for x in r["pieces"][:5]:
        p = chance(x["s"], x["words"], x["rank"] == 0)
        if p >= cut and x["f"] not in given and (x["ok"] or x["s"] >= SURE): best[x["f"]] = max(best.get(x["f"], 0), p)
    return best


def given(r, *readings, cap=7):
    """the union of some readings of the whole message, best first, then the sentences'"""
    best = {}
    for x in readings:
        for f, p in whole(r, **x).items(): best[f] = max(best.get(f, 0), p)
    out = sorted(best, key=lambda f: -best[f])[:cap]; more = pieces(r, out); return out + sorted(more, key=lambda f: -more[f])[:max(0, 5 - len(out))]


def interval(d, groups, n=2000):
    by = {}
    for x, g in zip(d, groups): by[g] = by.get(g, 0) + x
    v = np.array(list(by.values())); s = np.sort(v[np.random.default_rng(0).integers(0, len(v), (n, len(v)))].sum(1)); return f"({s[n // 40]:+d} to {s[-n // 40 - 1]:+d})"


def merged(way, cut=.30, veto=None, share=None, rise=None, empty=False, instead=False):
    """facts the message alone gives, and those it gives after the agent's words from *cut*; veto: one the message alone gives must read at least so
    after the agent's words too; share: instead, one reading, the mean of both logits with this share for the one in context, from *cut*; rise: a fact
    joins only when the agent's words bring it this much closer by cosine; empty: only where the message alone gives nothing; instead: the message
    alone is not read at all"""
    return dict(way=way, cut=cut, veto=veto, share=share, rise=rise, empty=empty, instead=instead)


def lay(r, rule):
    if rule is None: return given(r, dict(way="m"))
    w = rule["way"]
    if r["ways"][w]["same"]: return given(r, dict(way="m"))
    if rule["share"] is not None:
        a, b = r["ways"]["m"], r["ways"][w]; best = {}
        for i, f in enumerate(r["facts"]):
            s = (1 - rule["share"]) * a["adapter"][i] + rule["share"] * b["adapter"][i]; place = min(a["rank"][i], b["rank"][i]); p = chance(s, a["words"][i], place == 0)
            if (f in r["base"] or (place < 5 and (a["fits"][i] or s >= SURE))) and p >= rule["cut"]: best[f] = p
        out = sorted(best, key=lambda f: -best[f])[:7]
    else:
        own = whole(r, "m") if (r["ask"] or r["base"]) and not rule["instead"] else {}
        if rule["veto"]: low = whole(r, w, cut=rule["veto"], names="m", nearest=99); own = {f: p for f, p in own.items() if f in low}
        nearer = lambda f: rule["rise"] is None or r["ways"][w]["cos"][r["facts"].index(f)] - r["ways"]["m"]["cos"][r["facts"].index(f)] >= rule["rise"]
        if not (rule["empty"] and given(r, dict(way="m"))):
            for f, p in whole(r, w, cut=rule["cut"], names="m").items():
                if f in own or nearer(f): own[f] = max(own.get(f, 0), p)
        out = sorted(own, key=lambda f: -own[f])[:7]
    more = pieces(r, out); return out + sorted(more, key=lambda f: -more[f])[:max(0, 5 - len(out))]


def compare(name, rows, right, rules, group):
    """right, wrong and wrong-of-another-topic given under each rule, against the message alone; right: {id: (needed, near)}"""
    count = lambda r, got: (len(set(got) & right[r["id"]][0]), len(set(got) & right[r["id"]][1]), len(set(got) - right[r["id"]][0] - right[r["id"]][1])); base = [count(r, lay(r, None)) for r in rows]; g = [group(r) for r in rows]
    print(f"== {name}: {len(rows)} messages, {sum(len(right[r['id']][0]) for r in rows)} needed; now {sum(b[0] for b in base)} right, {sum(b[1] for b in base)} near and {sum(b[2] for b in base)} far wrong")
    for title, rule in rules.items():
        t = [count(r, lay(r, rule)) for r in rows]; d = [[x[i] - y[i] for x, y in zip(t, base)] for i in (0, 1, 2)]
        print(f"  {title:44s} right {sum(d[0]):+4d} {interval(d[0], g):14s} wrong {sum(d[1]) + sum(d[2]):+4d} {interval([a + b for a, b in zip(d[1], d[2])], g)}")


if __name__ == "__main__":
    # python rules.py <sets.json> <recorded.jsonl> [more pairs of the two]
    for sets, path in zip(sys.argv[1::2], sys.argv[2::2]):
        sets, rows = json.loads(Path(sets).read_text(encoding="utf-8")), [r for r in map(json.loads, Path(path).read_text(encoding="utf-8").splitlines()) if not r["degraded"]]; messages = {m["id"]: m for v in sets.values() for s in v for m in s["messages"]}
        right = {i: ({f for f, k in m["labels"].items() if k in ("yes", "ctx")}, {f for f, k in m["labels"].items() if k in ("no", "trap")}) if "labels" in m else (set(m["right"]), set()) for i, m in messages.items()}
        rules = {f"{w} {t}": merged(w, **k) for w in rows[0]["ways"] if w in ("plain:t200", "plain:e400") for t, k in {"or, from .10": dict(cut=.10), "or, from .20": dict(cut=.20), "or, from .30": dict(cut=.30), "or, from .50": dict(cut=.50), "or, from .30, veto .02": dict(cut=.30, veto=.02), "or, from .30, veto .04": dict(cut=.30, veto=.04), "mean of both, .10": dict(share=.5, cut=.10), "mean, .15": dict(share=.5, cut=.15),
                 "instead of it alone, .10": dict(cut=.10, instead=True), "or, .30, where nothing was given": dict(cut=.30, empty=True), "or, .10, where nothing was given": dict(cut=.10, empty=True), **{f"or, {c:.2f}, {d:.2f} nearer": dict(cut=c, rise=d) for c in (.10, .20, .30, .40, .50, .60) for d in (.05, .08, .12)}}.items()}
        context = "labels" in next(iter(messages[r["id"]] for r in rows)); parts = {s: [r for r in rows if r["store"] == s] for s in dict.fromkeys(r["store"] for r in rows)} if context else {"alone": [r for r in rows if r["kind"] == "clean"], "long": [r for r in rows if r["kind"] != "clean"]}
        if context and len(parts) > 1: parts["all"] = rows
        for n, some in parts.items():
            if some: compare(f"{Path(path).stem} {n}", some, right, rules, (lambda r: r["id"].rsplit("/", 1)[0]) if context else (lambda r: r["id"].split("/")[0] if r["store"] == "dev" else r["id"]))
