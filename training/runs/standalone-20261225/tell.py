"""python tell.py <sets dir> <out.jsonl> ...    per set and way: given right/wrong/unlabelled without -> with the check, what it took, and its cost"""
import collections, json, statistics, sys
from pathlib import Path
sets, *outs = sys.argv[1:]
label, needs = {}, {}
for p in ("w2", "w1", "d1", "new", "new2", "w2l", "W1l", "talks", "unrelated"):
    for which, stores in json.loads(Path(sets, p + ".json").read_text(encoding="utf-8")).items():
        for s in stores:
            for m in s["messages"]:
                key = which, m["id"]; needs[key] = set(m["right"]); label[key] = m.get("labels"), set(m.get("unsure") or ())
def kind(key, f):
    labels, unsure = label[key]
    if f in needs[key]: return "right"
    if labels is None: return "unsure" if f in unsure else "wrong"
    return {"no": "wrong", "trap": "wrong", None: "none"}.get(labels.get(f), "unsure")
rows = [json.loads(l) for p in outs for l in Path(p).read_text(encoding="utf-8").splitlines()]
groups = collections.defaultdict(list)
for r in rows: groups[r["set"], r["way"]].append(r)
taken = collections.defaultdict(list)
for (which, way), some in groups.items():
    late = sum(bool(r["late"]) for r in some); some = [r for r in some if not r["late"]]
    count = {k: collections.Counter(kind((which, r["id"]), f) for r in some for f in r[k]) for k in ("off", "on")}
    back = collections.Counter(); 
    for r in some:
        strict = dict(map(tuple, r["weak"]))
        for f in set(r["off"]) - set(r["on"]): k = kind((which, r["id"]), f); back[k] += 1; taken[way].append((k, which, r["id"], f, strict.get(f), r["score"], r["near"]))
    asked = [r for r in some if r["ms"]]
    print(f"{which:10}{way:6} {len(some):4} msgs {late} late | " + ", ".join(f"{k} {count['off'][k]}->{count['on'][k]}" for k in ("right", "wrong", "unsure", "none")) + f" | took {dict(back)} | asked {len(asked)}, median {statistics.median([r['ms'] for r in asked] or [0]):.0f} ms | store-gained {sum(bool(set(r['on']) - set(r['off'])) for r in some)}")
print("\nright facts taken:")
for way, t in taken.items():
    for x in t:
        if x[0] == "right": print(way, *x[1:])
if "-q" not in sys.argv: json.dump({w: t for w, t in taken.items()}, open("taken.json", "w"))
