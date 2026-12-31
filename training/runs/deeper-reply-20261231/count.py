"""What the facts found behind the agent's last reply change in the deeper look, by PLAN.md. python count.py <folder with rec/reply, rec/now and sets-d6.json> <the working folder deep-20261229>
A message counts +1 for a fact that is labelled yes or ctx, -1 for no or trap, 0 for part or unsure. Beside main: rec/now for R-D6, else product/final of 2026-12-29 (the same card). Intervals: the messages of one topic drawn
again together, 95%. What nobody has judged goes to bare.json in the first folder; judged.jsonl there ({set, id, fact, score: 2 yes, 1 part, 0 no}) is read where it is."""
import json, os, sys
from pathlib import Path
new, work = (Path(p).resolve() for p in sys.argv[1:3]); sys.argv = sys.argv[:1]; sys.stdout.reconfigure(encoding="utf-8")
os.chdir(work / "../mlp-20261228"); sys.path.insert(0, ".")
from common import *; from count import relabel; from pick2 import side
lab, where = relabel(judged(), "part"), side(PLAN)
for path in ("../hard-20261226/corpus-work/d5/sets-d5-pooled.json", new / "sets-d6.json"):
    for s, stores in json.load(open(path, encoding="utf-8")).items():
        for st in stores:
            for m in st["messages"]: lab[s, m["id"]] = m
for path in (work / "labels-deep.jsonl", work / "../gap-20261230/labels-gap.jsonl", new / "judged.jsonl"):
    for r in jl(path) if Path(path).exists() else ():
        k = r["set"], r["id"]
        if r["fact"] not in lab[k]["labels"] or path.parent == work: lab[k] = dict(lab[k], labels={**lab[k]["labels"], r["fact"]: {2: "yes", 1: "part", 0: "no"}[r["score"]]})
K = {"yes": 1, "ctx": 1, "no": -1, "trap": -1}; say = lambda k, f: K.get(lab[k]["labels"].get(f), 0 if f in lab[k]["labels"] else None)
load = lambda d: {(p.stem, r["id"]): r for p in sorted(Path(d).glob("*.jsonl")) for r in jl(p)}
reply, main = load(new / "rec/reply"), {**load(work / "product/final"), **load(new / "rec/now")}
half = lambda k: "R-D6" if k[0] == "D6" else "exams" if k[0][:2] in ("D4", "D5") else where.get(k); bare = []
print(len(reply), "messages recorded,", sum(bool(r["degraded"]) for r in reply.values()), "degraded; given before the turn not as on main:", sum(set(r["given"]) != set(main[k]["given"]) for k, r in reply.items() if k in main), "; not on main:", sum(k not in main for k in reply))
for name in ("exams", "look", "pick", "R-D6"):
    ks = [k for k in reply if k in main and half(k) == name and not main[k]["given"]]
    if not ks: continue
    a, b = ({k: r[k]["deeper"][:1] for k in ks} for r in (main, reply)); v = lambda of, k: say(k, of[k][0]) if of[k] else 0; bare += [[*k, f] for of in (a, b) for k in ks for f in of[k] if say(k, f) is None]
    d = [(v(b, k) or 0) - (v(a, k) or 0) for k in ks]; odd = [k for k in ks if a[k] != b[k]]; still = [k for k in ks if not any(K.get(x) == 1 for x in lab[k]["labels"].values())]; t = lambda of: collections.Counter(v(of, k) for k in ks if of[k]); x, y = t(a), t(b)
    print(f"== {name}: {len(ks)} messages that got nothing behind a reply | right {x[1]} -> {y[1]}, wrong {x[-1]} -> {y[-1]}, neither {x[0]} -> {y[0]}, not judged {x[None]} -> {y[None]} | net {sum(d):+d} ({l.span(d, [(k[0], lab[k].get('group') or k[1]) for k in ks])}) | another answer in {len(odd)}: right ones lost {sum(v(a, k) == 1 and v(b, k) != 1 for k in odd)} | need nothing {len(still)}, given one {sum(bool(a[k]) for k in still)} -> {sum(bool(b[k]) for k in still)} | read in ms, median {sorted(main[k]['ready'] for k in ks)[len(ks) // 2]:.0f} -> {sorted(reply[k]['ready'] for k in ks)[len(ks) // 2]:.0f}")
json.dump(sorted(map(list, {tuple(b) for b in bare})), open(new / "bare.json", "w")); print("to judge:", len({tuple(b) for b in bare}))
