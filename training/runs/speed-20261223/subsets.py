"""Question sets for ask.py made from others, on the machine that holds the readings.
    python subsets.py deep <sets.json> <dense.json> <out.json> <share> <most>     every pool with the closest share of its store, at most so many
    python subsets.py add <sets.json> <extra.json> <out.json>                      every pool with the facts named for it, by their place in the store
    python subsets.py top <sets.json> <readings.npz,...> <out.json> <n>           the first n of each pool by the strict reading: what a second reading reads"""
import json, sys
from pathlib import Path
import numpy as np

how, sets, other, out, *rest = sys.argv[1:]
sets = json.loads(Path(sets).read_text(encoding="utf-8")); made = {}
near = json.loads(Path(other).read_text(encoding="utf-8")) if how != "top" else {k: v for p in other.split(",") for k, v in np.load(p).items()}
for name, stores in sets.items():
    if name == "lme": continue
    made[name] = []
    for s in stores:
        kept = []
        for q in s["questions"]:
            if how == "deep":
                ids = list(dict.fromkeys(q["ids"] + near[f"{name}|{q['key']}"][:max(10, min(int(rest[1]), round(float(rest[0]) * len(s["facts"]))))]))
            elif how == "add":
                ids = q["ids"] + [list(s["facts"])[i] for i in near[f"{name}|{q['key']}"]]
            else:
                z = near.get(f"strict|{q['key']}")
                if z is None: continue
                ids = [q["ids"][i] for i in np.argsort(z[:, 0] - z[:, 1], kind="stable")[:int(rest[0])]]
            kept.append(dict(q, ids=ids, was=None))
        if kept: made[name].append(dict(s, questions=kept))
Path(out).write_text(json.dumps(made, ensure_ascii=False), encoding="utf-8")
print({n: (sum(len(s["questions"]) for s in v), sum(len(q["ids"]) for s in v for q in s["questions"])) for n, v in made.items()})
