"""What the standalone check takes back with the adapter in use: python tell_gate.py <gate-*.jsonl> ...   (run in work/mlp-20261228, for common.py)"""
import collections, json, sys
sys.path.insert(0, "."); sys.stdout.reconfigure(encoding="utf-8")
from common import *
from count import relabel
lab = relabel(judged(), "part")
for s, stores in json.load(open("../hard-20261226/corpus-work/d5/sets-d5-pooled.json", encoding="utf-8")).items():
    for st in stores:
        for m in st["messages"]: lab[s, m["id"]] = m; M[s, m["id"]] = (m, st["facts"])
rows = {(r["set"], r["id"], r["way"]): r for p in sys.argv[1:] for r in jl(p)}; KIND = {"yes": "right", "ctx": "right", "no": "wrong", "trap": "wrong"}
name = lambda k, f: KIND.get(lab[k]["labels"].get(f), lab[k]["labels"].get(f) or "nobody") if k in lab else "no set"
tally = collections.defaultdict(collections.Counter); shown = []
for (s, i, way), r in rows.items():
    t = tally[way, s]; t["messages"] += 1; t["late"] += bool(r["late"]); t["asked"] += r["score"] is not None
    if not r["back"]: continue
    gone, new = set(r["off"]) - set(r["on"]), set(r["on"]) - set(r["off"]); t["took"] += 1
    for f in gone: t["- " + name((s, i), f)] += 1
    for f in new: t["+ " + name((s, i), f)] += 1
    read = dict(map(tuple, r["weak"])); shown += [(way, s, i, r["score"], read.get(f), name((s, i), f)) for f in gone]
for k, t in sorted(tally.items()): print(*k, dict(t))
for way in ("alone", "reply"):
    t = sum((v for k, v in tally.items() if k[0] == way), collections.Counter()); print("ALL", way, dict(t))
print("\nright ones taken back:"); [print("  ", *x) for x in shown if x[5] == "right"]
