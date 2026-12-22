"""Each adapter at the cut where it lets through no more of the wrong ones than the shipped one does at the product's cut."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from agents_memory_ledger.engine.semantic import judged_recall
CUTS = {"alone": .10, "whole": .10, "piece": .40}
def bar(p):  # the reading at which the product's probability reaches p: no shared word, the closest fact
    lo, hi = -20.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2; lo, hi = (lo, mid) if judged_recall.probability(mid, False, True) >= p else (mid, hi)
    return hi
def at(scores, rows, allowed):
    """(hits by group, the cut) at the lowest cut that lets no more than *allowed* wrong ones through."""
    wrong = sorted((s for s, r in zip(scores, rows) if r["side"] == "no"), reverse=True); cut = wrong[allowed] + 1e-6 if allowed < len(wrong) else -99
    hits = {}
    for s, r in zip(scores, rows):
        if r["side"] == "yes": hits[r["id"]] = hits.get(r["id"], 0) + (s >= cut)
    return hits, cut
def table(scores, rows, form):
    keep = [i for i, r in enumerate(rows) if r["form"] == form]; rs = [rows[i] for i in keep]; pick = {n: [v[i] for i in keep] for n, v in scores.items()}
    b = bar(CUTS[form]); allowed = sum(s >= b for s, r in zip(pick["shipped"], rs) if r["side"] == "no"); base, _ = at(pick["shipped"], rs, allowed); out = []
    for n, v in pick.items():
        hits, cut = at(v, rs, allowed); d = [hits[g] - base[g] for g in base]; rng = random.Random(0); draws = sorted(sum(rng.choices(d, k=len(d))) for _ in range(4000))
        y = [s for s, r in zip(v, rs) if r["side"] == "yes"]; w = [s for s, r in zip(v, rs) if r["side"] == "no"]; auc = sum((a > c) + .5 * (a == c) for a in y for c in w) / len(y) / len(w)
        out.append((n, sum(hits.values()), sum(d), draws[100], draws[3899], auc, cut, sum(s >= b for s in y), sum(s >= b for s in w)))
    return out, allowed, sum(r["side"] == "yes" for r in rs), sum(r["side"] == "no" for r in rs)
def best(scores, rows, n): return [r[0] for r in sorted(table(scores, rows, "alone")[0], key=lambda r: -r[1]) if r[0] != "shipped"][:n]
if __name__ == "__main__":
    import screen
    done = json.loads(screen.OUT.read_text(encoding="utf-8")); alone, dressed = screen.forms()
    for form in CUTS:
        scores, rows = (done["alone"], alone) if form == "alone" else (done["dressed"], dressed)
        if "shipped" not in scores: continue
        t, allowed, y, n = table(scores, rows, form); print(f"\n{form}: {y} to give, {n} not to; every one held to {allowed} wrong"); print(f"{'adapter':14}{'right':>6}{'change':>8}  95%           AUC    cut    | at today's cut right/wrong")
        for r in sorted(t, key=lambda r: -r[1]): print(f"{r[0]:14}{r[1]:6}{r[2]:+8}  [{r[3]:+4}, {r[4]:+4}]  {r[5]:.3f} {r[6]:+6.2f}   | {r[7]}/{r[8]}")
