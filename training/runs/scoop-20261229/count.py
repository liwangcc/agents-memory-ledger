"""What the deeper look brings in the product, by the rules of PLAN.md. python count.py <folder of record.py's records> <the working folder deep-20261229> [<another folder, the same tree or main's, for the noise>]
right: labelled yes or ctx; wrong: no or trap; part: neither way; ?: nobody has judged it (written to bare-product.json there). Intervals: the messages of one topic drawn again together, 95%."""
import os, sys
from pathlib import Path
folder, work, *again = map(lambda p: Path(p).resolve(), sys.argv[1:]); sys.argv = sys.argv[:1]; sys.stdout.reconfigure(encoding="utf-8")
os.chdir(work / "../mlp-20261228"); sys.path.insert(0, ".")
from common import *; from count import relabel; from pick2 import side
lab, where = relabel(judged(), "part"), side(PLAN)
for s, stores in json.load(open("../hard-20261226/corpus-work/d5/sets-d5-pooled.json", encoding="utf-8")).items():
    for st in stores:
        for m in st["messages"]: lab[s, m["id"]] = m
for r in jl(work / "labels-deep.jsonl"): lab[r["set"], r["id"]] = dict(lab[r["set"], r["id"]], labels={**lab[r["set"], r["id"]]["labels"], r["fact"]: {2: "yes", 1: "part", 0: "no"}[r["score"]]})
K = {"yes": 1, "ctx": 1, "no": -1, "trap": -1}; say = lambda k, f: K.get(lab[k]["labels"].get(f), 0 if f in lab[k]["labels"] else None)
load = lambda d: {(p.stem, r["id"]): r for p in sorted(Path(d).glob("*.jsonl")) for r in jl(p)}
rec, first = load(folder), load("rec/first"); rec = {k: r for k, r in rec.items() if k in lab}; print(len(rec), "messages,", sum(bool(r["degraded"]) for r in rec.values()), "degraded")
half = lambda k: "exams" if k[0][:2] in ("D4", "D5") else where.get(k); bare = []
for name in ("exams", "look", "pick"):
    ks = [k for k in rec if half(k) == name]; none = [k for k in ks if not rec[k]["given"]]; need = {k: {f for f, v in lab[k]["labels"].items() if K.get(v) == 1} for k in ks}; got = {k: rec[k]["deeper"] for k in ks}
    assert not [k for k in ks if rec[k]["given"] and got[k]] and max(map(len, got.values()), default=0) < 2; v = {k: say(k, got[k][0]) for k in ks if got[k]}; t = collections.Counter(v.values()); bare += [[*k, got[k][0]] for k, y in v.items() if y is None]
    g = [(k[0], lab[k].get("group") or k[1]) for k in ks]; d = [int(v.get(k, 0) == 1) - int(v.get(k, 0) == -1) if k in v and v[k] is not None else 0 for k in ks]; still = [k for k in ks if not need[k]]
    print(f"== {name}: {len(ks)} messages, {len(none)} got nothing | right +{t[1]} wrong +{t[-1]} part +{t[0]} ? +{t[None]} | net {t[1] - t[-1]:+d} ({l.span(d, g)}) | need nothing: {len(still)}, given one: {sum(k in v for k in still)}, {sum(k in v for k in still) / max(1, len(still)):.1%} | ready after ms, median {sorted(rec[k]['ready'] for k in none)[len(none) // 2]:.0f}, most {max(rec[k]['ready'] for k in none):.0f}")
    kept = [k for k in none if rec[k]["good"] and not got[k]]; print(f"   read well enough and not handed over: {len(kept)}, of these right {sum(say(k, rec[k]['good'][0]) == 1 for k in kept)}, wrong {sum(say(k, rec[k]['good'][0]) == -1 for k in kept)}; taken back before in {sum(rec[k]['good'][0] in rec[k]['back'] for k in kept)}")
for title, other in [("rec/first", first), *((d.name, load(d)) for d in again)]:
    both = [k for k in rec if k in other]; odd = [k for k in both if set(rec[k]["given"]) != set(other[k]["given"])]; print(f"given before the turn, beside {title}: {len(both)} messages, not the same in {len(odd)}: facts only here {sum(len(set(rec[k]['given']) - set(other[k]['given'])) for k in odd)}, only there {sum(len(set(other[k]['given']) - set(rec[k]['given'])) for k in odd)}", odd[:8])
json.dump(bare, open(work / "bare-product.json", "w")); print("to judge:", len(bare))
