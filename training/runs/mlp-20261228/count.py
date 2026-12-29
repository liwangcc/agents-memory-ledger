"""The count of labels-20261228/COUNT.md, on any two recordings, with labels.jsonl and labels-more.jsonl. python count.py <first folder|replay:e0|replay:name:rule.json> <second> [set,set,...] [json file for the result]
A fact given and judged by nobody stops it (BARE=1: counts it as neither, and says how many). Groups: LoCoMo, the other older sets, the newer ones, R-D4, together (dev), without LoCoMo; all recorded, and the shared sets."""
import os, sys
from common import *
GROUPS = (("LoCoMo", lambda s: s in LOCOMO), ("other older", lambda s: s in OLDER), ("newer", lambda s: s in l.NEW), ("R-D4 C", lambda s: s == "D4C"), ("R-D4 G", lambda s: s == "D4G"), ("R-D4", lambda s: s[:2] == "D4"), ("dev together", lambda s: s[:2] != "D4"), ("without LoCoMo", lambda s: s not in LOCOMO and s[:2] != "D4"))
def recorded(folder): return {(p.stem, i): r["given"] for p in Path(folder).glob("*.jsonl") if "pairs" not in p.stem and p.stem in l.SETS for i, r in l.load(p).items() if not r["degraded"]}
def replayed(e, rule=None):
    rule = dict(rule or {}); less = rule.pop("less", 0.); rule.pop("lam", 0)
    return {k: rp.given(r, less, True, **rule) for k, r in records(e, None if e == "e0" else KNOTS).items()}
def source(x):
    if not x.startswith("replay:"): return recorded(x)
    _, e, *r = x.split(":", 2); return replayed(e, json.load(open(r[0])) if r else None)
def relabel(score, one):
    out = {}; say = {2: "yes", 1: one, 0: "no"}
    for k, (m, _) in M.items(): out[k] = dict(m, labels={**{f: say[v] for f, v in score.get(k, {}).items()}, **l.marks(m)})
    return out
def rows(msgs, a, b, strict=True):
    out, bare_ = [], []
    for k in a:
        if k not in b or k not in msgs: continue
        m = msgs[k]; lab = m["labels"]; bare_ += [(k, f) for f in {*a[k], *b[k]} if f not in lab]
        r = lambda some: any(lab.get(f) in ("yes", "ctx") for f in some); out.append((k[0], m.get("group") or m["id"], *l.cells(m, a[k], b[k]), r(b[k]) - r(a[k]), k[1]))
    if bare_:
        if strict: raise SystemExit(f"{len(bare_)} facts nobody judged: {dict(collections.Counter(k[0] for k, _ in bare_))}")
        print("   not judged, counted as neither:", len(bare_), dict(collections.Counter(k[0] for k, _ in bare_)))
    return out
def nets(some): v = [r[2] + r[4] - r[3] - r[5] for r in some]; return sum(v), l.span(v, [r[1] for r in some])
def line(some):
    t = [sum(r[i] for r in some) for i in range(2, 6)]; n, sp = nets(some); g = [r[1] for r in some]; msg = [r[6] for r in some]
    return dict(messages=len(some), right_gained=t[0], right_lost=t[1], wrong_gone=t[2], wrong_added=t[3], net=n, span=sp, right_span=l.span([r[2] - r[3] for r in some], g), wrong_span=l.span([r[5] - r[4] for r in some], g), msg_gained=msg.count(1), msg_lost=msg.count(-1), msg_span=l.span(msg, g))
def report(title, rs, shared=True):
    out = {}
    for where, sets in (("all recorded", None), ("shared", SHARED)) if shared else (("all recorded", None),):
        for g, has in GROUPS:
            some = [r for r in rs if has(r[0]) and (sets is None or r[0] in sets)]
            if not some: continue
            o = out[f"{where}/{g}"] = line(some); print(f"   {title:10s} {where:12s} {g:14s} {o['messages']:4d} | right +{o['right_gained']} -{o['right_lost']} ({o['right_span']}), wrong -{o['wrong_gone']} +{o['wrong_added']} ({o['wrong_span']}) | NET {o['net']:+d} ({o['span']}) | messages +{o['msg_gained']} -{o['msg_lost']} ({o['msg_span']})")
    return out
def main(first, second, sets="", save=""):
    a, b = source(first), source(second); keep = set(sets.split(",")) if sets else None; score = judged(); res = {}
    if keep: a = {k: v for k, v in a.items() if k[0] in keep}
    if os.environ.get("HALF"):  # HALF=pick: only the half that limits are picked on. HALF=look is a look, to be written in ITER.md
        from pick2 import side; where = side(PLAN); a = {k: v for k, v in a.items() if where.get(k) == os.environ["HALF"]}
    for t, one in (("main view", "part"), ("1 is right", "yes"), ("1 is wrong", "no"))[:3 if os.environ.get("ALL") == "1" else 1]:  # ALL=1: the two other views too
        rs = rows(relabel(score, one), a, b, os.environ.get("BARE") != "1"); res[t] = report(t, rs)
        if one == "part": by = collections.defaultdict(list); [by[r[0]].append(r) for r in rs]; print("   net by set:", {s: f"{nets(x)[0]:+d} ({nets(x)[1]})" for s, x in by.items()}); res["by set"] = {s: line(x) for s, x in by.items()}
    lab = relabel(score, "part"); c = collections.Counter()
    for k in a:
        if k in b and k in lab:
            for w, some in (("adds", set(b[k]) - set(a[k])), ("drops", set(a[k]) - set(b[k]))): c.update((("LoCoMo" if k[0] in LOCOMO else "rest"), w, {"yes": "right", "ctx": "right", "no": "wrong", "trap": "wrong"}.get(lab[k]["labels"].get(f), lab[k]["labels"].get(f))) for f in some)
    print("   ", {" ".join(map(str, k)): v for k, v in sorted(c.items(), key=str)})
    if save: Path(save).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
if __name__ == "__main__": main(*sys.argv[1:])
