"""Offline: what the product would show with each adapter, threshold and number of pairs, from record.py and read.py.
    pick.py <adapter>...    the shipped one at today's cuts, then each adapter at the cuts that show no more wrong than it does
Right and wrong are counted over messages: a right fact is one the question needs, a wrong one is any other shown (unsure ones
are not counted). Questions alone are held to the wrong ones of today, and so are long messages."""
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
if __name__ == "__main__":
    suites = [Suite(w) for w in ("dev", "old") if (H / f"work/reads-{w}.json").exists()]
    for s in suites:
        s.load("shipped"); base = s.count("shipped", *CUTS); n = {c: sum(len(r["yes"]) for r in s.rows if (r["kind"] == "clean") == c) for c in (True, False)}
        print(f"\n{s.which}: shipped {CUTS}  alone {total(base, True, 0)}/{n[True]} right, {total(base, True, 1)} wrong | long {total(base, False, 0)}/{n[False]} right, {total(base, False, 1)} wrong"); s.base = base
    for name in sys.argv[1:] or ["shipped"]:
        for s in suites: s.load(name)
        for k in (5, 10):
            # the cut for the whole message is fixed on questions asked alone, the one for pieces on long messages; both suites have to hold
            fits = lambda whole, piece, clean: all(total(s.count(name, whole, piece, k), clean, 1) <= total(s.base, clean, 1) for s in suites)
            whole = next((w for w in WHOLE if fits(w, 1.1, True)), None); piece = next((p for p in PIECE if whole and fits(whole, p, False)), None)
            print(f"\n{name}, {k} pairs of pieces: whole {whole}, piece {piece}")
            if piece is None: continue
            for s in suites:
                c = s.count(name, whole, piece, k); print(f"  {s.which:4}", " | ".join(f"{'alone' if clean else 'long'}: right {total(c, clean, 0)} ({total(c, clean, 0) - total(s.base, clean, 0):+}, 95% {interval(c, s.base, clean, 0)}), wrong {total(c, clean, 1)} ({total(c, clean, 1) - total(s.base, clean, 1):+})" for clean in (True, False)))
