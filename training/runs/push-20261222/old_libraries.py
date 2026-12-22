"""The shortcut gauge on the old training libraries the shipped adapter learnt from (read-only, no text printed)."""
import collections, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "recall")); import shortcuts as s
D = Path(__file__).resolve().parents[4] / "hermes-optimization/memory/recall-race/finetune/data"; pairs, kinds = [], collections.Counter()
for n in range(1, 31):
    if n in (10, 20, 30): continue
    lib = json.loads((D / f"lib_{n:02}.json").read_bytes())
    for i, m in enumerate(lib["msgs"]):
        kind, text, want = m
        if n == 5 and i == 18: continue
        kinds[kind] += 1
        for f in lib["facts"]: pairs.append(dict(q=text, doc=f[1], y=f[0] in want, group=n, k=kind))
if __name__ == "__main__":
    yes = [p for p in pairs if p["y"]]; print(len(pairs), "pairs,", len(yes), "to give; kinds", dict(kinds))
    print("every pair   ", {k: v["auc"] for k, v in s.gauge(pairs).items()})
    near = [p for p in pairs if p["y"] or s.shared(p["q"], p["doc"]) > 0]; print("no that share something:", len(near) - len(yes)); print("against those", {k: v["auc"] for k, v in s.gauge(near).items()})
    for k in kinds:
        y = [s.shared(p["q"], p["doc"]) for p in yes if p["k"] == k]
        if y: print(f"  {k}: {len(y)} to give, share nothing with the question {sum(v == 0 for v in y) / len(y):.0%}")
