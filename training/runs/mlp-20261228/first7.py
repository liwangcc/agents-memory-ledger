"""What "the fact that reads best of all is given from -1" adds in the product (play7.py's records: given, and before: what was given without it), and the whole against main.
python first7.py <records> <main's records> ..."""
import sys; folder, *mains = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.stdout.reconfigure(encoding="utf-8")
from common import *; from count import relabel
from pick2 import side
lab = relabel(judged(), "part"); where = side(PLAN)
for s, stores in json.load(open("../hard-20261226/corpus-work/d5/sets-d5-pooled.json", encoding="utf-8")).items():
    for st in stores:
        for m in st["messages"]: lab[s, m["id"]] = m
extra = N / "labels-first.jsonl"  # judged for this rule: {"set", "id", "fact", "score"}
for r in jl(extra) if extra.exists() else (): lab[r["set"], r["id"]] = dict(lab[r["set"], r["id"]], labels={**lab[r["set"], r["id"]]["labels"], r["fact"]: {2: "yes", 1: "part", 0: "no"}[r["score"]]})
KIND = {"yes": 1, "ctx": 1, "no": -1, "trap": -1}; say = lambda k, f: KIND.get(lab[k]["labels"].get(f), 0 if f in lab[k]["labels"] else None)
rec = {(p.stem, r["id"]): r for p in Path(folder).glob("*.jsonl") if "pairs" not in p.stem for r in jl(p) if not r["degraded"]}
was = {(p.stem, r["id"]): r["given"] for d in mains for p in Path(d).glob("*.jsonl") if "pairs" not in p.stem for r in jl(p) if not r["degraded"]}
base = lambda r: r["given"] if r["before"] is None else [f for f in r["given"] if f in set(r["before"])]
odd = sum(len(set(r["given"]) - set(base(r))) > 1 for r in rec.values()); print(len(rec), "messages; more than one added in", odd, "| not in main's records:", sum(k not in was for k in rec), "| no labels:", sum(k not in lab for k in rec))
bare = [(k, f) for k, r in rec.items() if k in lab for f in r["given"] if f not in base(r) and say(k, f) is None]; json.dump([[*k, f] for k, f in bare], open("first-bare.json", "w")); print("added and judged by nobody:", len(bare), dict(collections.Counter(k[0] for k, _ in bare)))
def line(keys, a, b):
    d = [[], [], []]; g = []; q = 0
    for k in keys:
        x, y = [say(k, f) for f in a(k)], [say(k, f) for f in b(k)]; d[0].append(y.count(1) - x.count(1)); d[1].append(y.count(-1) - x.count(-1)); d[2].append((1 in y) - (1 in x)); g.append((k[0], lab[k].get("group") or k[1])); q += y.count(None) - x.count(None)
    t = lambda v: f"{sum(v):+d} ({l.span(v, g)})"; return f"right {t(d[0]):18s} wrong {t(d[1]):18s} net {t([p - q for p, q in zip(d[0], d[1])]):18s} messages {t(d[2]):18s} ? {q:+d}"
G = [("R-D4", lambda k: k[0][:2] == "D4"), ("R-D5", lambda k: k[0][:2] == "D5"), ("both exams", lambda k: k[0][0] == "D" and k[0][1] in "45"), ("newer dev", lambda k: k[0] in l.NEW and k[0][:2] not in ("D4", "D5")), ("older dev", lambda k: k[0] in OLDER), ("LoCoMo", lambda k: k[0] in LOCOMO), ("dev, all", lambda k: k[0][:2] not in ("D4", "D5") and k[0] != "P7"), ("dev, half never picked on", lambda k: where.get(k) == "look")]
for title, has in G:
    keys = [k for k in rec if has(k) and k in lab]
    if not keys: continue
    both = [k for k in keys if k in was]; print(f"== {title}: {len(keys)} messages, {sum(rec[k]['given'] != base(rec[k]) for k in keys)} got one more"); print("   the rule alone      ", line(keys, lambda k: base(rec[k]), lambda k: rec[k]["given"]))
    if both: print(f"   without it / main   ", line(both, lambda k: was[k], lambda k: base(rec[k])), f"({len(both)})"); print("   with it / main      ", line(both, lambda k: was[k], lambda k: rec[k]["given"]))
