"""How far a set of (question, fact, label) pairs can be told without understanding it. Run on every set before training on
it or trusting a score on it: on 2026-12-22 counting shared characters alone told 90% of gpt-4 (runs/push-20261222/README.md).
    python shortcuts.py selftest
gauge(pairs): pairs are dict(q, doc, y, group). AUC .5 tells nothing; below .5 the sign is turned round."""
import collections, math, re, sys
LIMITS = {"shared characters": (.45, .70), "question alone": (.45, .55), "fact alone": (.45, .55), "question length": (.40, .60), "fact length": (.40, .60)}
def grams(t, n=2): t = t.lower(); return {t[i:i + n] for i in range(len(t) - n + 1) if re.fullmatch(r"\w+", t[i:i + n])}
def shared(q, doc): g = grams(q); return len(g & grams(doc)) / max(1, len(g))
def auc(scores, labels):
    order = sorted(zip(scores, labels)); yes = sum(labels); below = won = at = 0
    while at < len(order):
        end = at
        while end < len(order) and order[end][0] == order[at][0]: end += 1
        y = sum(v for _, v in order[at:end]); n = end - at - y; won += y * (below + n / 2); below += n; at = end
    return won / yes / (len(order) - yes)
def wording(pairs, field, folds=5):
    """Naive Bayes on character pairs of one side only, each group scored by a model that never saw it."""
    names = sorted({p["group"] for p in pairs}); fold = {g: i % folds for i, g in enumerate(names)}; texts = [grams(p[field]) for p in pairs]; out = [0.0] * len(pairs)
    for k in range(folds):
        count, n = {0: collections.Counter(), 1: collections.Counter()}, [0, 0]
        for p, t in zip(pairs, texts):
            if fold[p["group"]] != k: count[p["y"]].update(t); n[p["y"]] += 1
        for i, (p, t) in enumerate(zip(pairs, texts)):
            if fold[p["group"]] == k: out[i] = sum(math.log((count[1][g] + .5) / (n[1] + 1)) - math.log((count[0][g] + .5) / (n[0] + 1)) for g in t)
    return out
def gauge(pairs):
    y = [int(p["y"]) for p in pairs]; pairs = [dict(p, y=v) for p, v in zip(pairs, y)]
    found = {"shared characters": auc([shared(p["q"], p["doc"]) for p in pairs], y), "question alone": auc(wording(pairs, "q"), y), "fact alone": auc(wording(pairs, "doc"), y),
             "question length": auc([len(p["q"]) for p in pairs], y), "fact length": auc([len(p["doc"]) for p in pairs], y)}
    return {k: dict(auc=round(v, 3), ok=LIMITS[k][0] <= v <= LIMITS[k][1]) for k, v in found.items()}
def selftest():
    assert auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1 and auc([1, 1], [0, 1]) == .5
    topics = [f"事项{chr(0x4e00 + 7 * i)}{chr(0x5000 + 11 * i)}" for i in range(60)]; told, square = [], []
    for i, t in enumerate(topics):
        told += [dict(q="帮我看看这个怎么弄", doc=f"{t}每周五交", y=1, group=i), dict(q=f"{t}是谁发明的", doc=f"{t}每周五交", y=0, group=i)]
        square += [dict(q=q, doc=d, y=int(a == b), group=i) for a, q in enumerate((f"{t}什么时候交", f"{t}写多细")) for b, d in enumerate((f"{t}每周五交", f"{t}一句话带过"))]
    bad, good = gauge(told), gauge(square); assert not bad["shared characters"]["ok"] and not bad["question alone"]["ok"], bad
    assert all(good[k]["ok"] for k in ("question alone", "fact alone", "question length", "fact length")), good; print("selftest ok")
if __name__ == "__main__" and sys.argv[1:] == ["selftest"]: selftest()
