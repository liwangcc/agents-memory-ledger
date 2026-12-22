"""Offline: what the product would show with each adapter, threshold and number of pairs, from record.py and read.py.
    pick.py <adapter>...    the shipped one at today's cuts, then each adapter with 5 and 10 pairs of pieces
The rule, fixed before any score was seen: neither set, neither questions alone nor long messages, may show more wrong facts than
the shipped adapter does today; of the cuts that hold to that, the ones with the most right facts over both sets.
Right and wrong are counted over messages: a right fact is one the question needs, a wrong one is any other shown (unsure ones
are not counted)."""
import json, random, sys
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H), str(H.parents[2] / "src")]
import read
from agents_memory_ledger.engine.semantic import judged_recall as j
CUTS = (.10, .40); WHOLE = (.05, .07, .10, .13, .16, .20, .25, .30, .35, .40, .45, .50, .55, .60, .65, .70, .75, .80, .85, .90, .95); PIECE = WHOLE[4:] + (.97, .98, .99)
class Suite:
    def __init__(self, which):
        d = json.loads((H / f"work/reads-{which}.json").read_text(encoding="utf-8")); self.which, self.rows, self.facts, self.pairs, self.scores = which, d["rows"], d["facts"], read.pairs(which), {}
    def load(self, name): self.scores[name] = dict(zip(self.pairs, json.loads((H / f"work/scores-{self.which}-{name}.json").read_text()), strict=True))
    def shown(self, r, name, whole, piece, k=5):
        """judged_recall.decide and pieces.added over the recorded candidates, with this adapter's readings."""
        s, text = self.scores[name], lambda f: self.facts[f"{r['store']}|{f}"]; out, w = [], r.get("whole")
        if w:
            facts = [dict(fact_id=x["f"], cos=x["cos"], rank=x["rank"], strict=s[r["q"], text(x["f"])]) for x in w["facts"]]; ok = {x["f"]: x["ok"] for x in w["facts"]}
            j._SHOW["instinct-2b-int8", "try"] = whole; out = j.decide(facts, w["base"], set(w["words"]), w["ask"], w["tau"], w["cap"], ok.get, "instinct-2b-int8", judge_adapter_sha256="try")[0]
        best = {}
        for x in r.get("pieces", ())[:k]:
            p = j.probability(s[x["q"], text(x["f"])], x["words"], x["rank"] == 0)
            if x["ok"] and p >= piece and x["f"] not in out: best[x["f"]] = max(best.get(x["f"], 0), p)
        return out + sorted(best, key=lambda f: -best[f])[:max(0, 5 - len(out))]
    def count(self, name, whole, piece, k=5):
        """{(kind is clean, id): [right, wrong]}"""
        out = {}
        for r in self.rows:
            c = out.setdefault((r["kind"] == "clean", r["id"]), [0, 0])
            for f in self.shown(r, name, whole, piece, k): c[0] += f in r["yes"]; c[1] += f not in r["yes"] and f not in r["unsure"]
        return out
def total(c, clean, i): return sum(v[i] for (k, _), v in c.items() if k == clean)
def interval(new, old, clean, i, n=4000):
    by = {}
    for (k, q), v in new.items():
        if k == clean: g = q.rsplit("/", 1)[0] if not q.startswith("R-A") else q; by[g] = by.get(g, 0) + v[i] - old[k, q][i]
    d = list(by.values()); rng = random.Random(0); draws = sorted(sum(rng.choices(d, k=len(d))) for _ in range(n)); return draws[n // 40], draws[-n // 40 - 1]
def readings(names):
    """How well each adapter tells the pairs of work/dev.jsonl apart, whatever the cut."""
    sys.path.insert(0, str(H.parents[2] / "training/recall")); import shortcuts
    rows = [json.loads(l) for l in (H / "work/dev.jsonl").read_text(encoding="utf-8").splitlines()]; pairs = read.pairs("pairs")
    for n in names:
        s = dict(zip(pairs, json.loads((H / f"work/scores-pairs-{n}.json").read_text()), strict=True)); yes = [r for r in rows if r["y"]]
        print(f"{n:8} AUC", {f: round(shortcuts.auc([s[r["q"], r["doc"]] for r in part], [r["y"] for r in part]), 3) for f in ("alone", "whole", "piece") for part in [[r for r in rows if r["form"] == f]]}, "against other groups", round(shortcuts.auc([s[r["q"], r["doc"]] for r in rows if r["y"] or r["form"] == "other"], [r["y"] for r in rows if r["y"] or r["form"] == "other"]), 3))
if __name__ == "__main__":
    names = sys.argv[1:]; readings(["shipped", *names]); suites = [Suite(w) for w in ("dev", "old")]; best = []
    for s in suites:
        s.load("shipped"); s.base = base = s.count("shipped", *CUTS); n = {c: sum(len(r["yes"]) for r in s.rows if (r["kind"] == "clean") == c) for c in (True, False)}
        print(f"{s.which}: shipped {CUTS}  alone {total(base, True, 0)}/{n[True]} right, {total(base, True, 1)} wrong | long {total(base, False, 0)}/{n[False]} right, {total(base, False, 1)} wrong")
    for name in names:
        for s in suites: s.load(name)
        for k in (5, 10):
            found = []
            for whole in WHOLE:  # wrong ones fall as either cut rises: the first piece cut that holds is the best one for this whole cut
                if any(total(s.count(name, whole, 1.1, k), c, 1) > total(s.base, c, 1) for s in suites for c in (True, False)): continue
                for piece in PIECE:
                    got = [s.count(name, whole, piece, k) for s in suites]
                    if all(total(c, False, 1) <= total(s.base, False, 1) for s, c in zip(suites, got)): found.append((sum(total(c, x, 0) for c in got for x in (True, False)), whole, piece, got)); break
            if not found: print(f"\n{name}, {k} pairs of pieces: no cut holds"); continue
            right, whole, piece, got = max(found, key=lambda f: f[:3]); best.append((right, name, whole, piece, k)); print(f"\n{name}, {k} pairs of pieces: whole {whole}, piece {piece}; right in all {right}")
            for s, c in zip(suites, got): print(f"  {s.which:4}", " | ".join(f"{'alone' if x else 'long'}: right {total(c, x, 0)} ({total(c, x, 0) - total(s.base, x, 0):+}, 95% {interval(c, s.base, x, 0)}), wrong {total(c, x, 1)} ({total(c, x, 1) - total(s.base, x, 1):+})" for x in (True, False)))
    if best: print("\nchosen", max(best), "| shipped right in all", sum(total(s.base, x, 0) for s in suites for x in (True, False)))
