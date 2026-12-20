"""Offline building blocks: first-stage ranks at any depth and store size, pools, and scoring against gold.

No model. Dense ranks come from the saved BGE-M3 vectors, BM25 from pipe.bm25, reranker scores from the cache."""
import json

import numpy as np

from pipe import SCALES, WORK, bm25, libraries, merged, text_id, unit
from metrics import mcnemar  # noqa: E402,F401 - rerank-cross

DEPTH = 200
TOP = 5
_VECTORS, _RANKS = {}, {}


def vectors(suite):
    if suite not in _VECTORS:
        data = np.load(WORK / f"vectors-{suite}.npz")
        _VECTORS[suite] = ({k: n for n, k in enumerate(data["ids"].tolist())}, data["vectors"])
    return _VECTORS[suite]


def stores(suite, scale=1):
    libs = libraries()[suite]
    return libs if suite == "lme" or scale == 1 else [merged(libs, g) for g in SCALES[scale]]


def ranks(suite, scale=1):
    """{question key: {"dense": [[doc, cos]], "sparse": [[doc, bm25]], "store": facts in its store}}, DEPTH deep.

    Ties by document key, as the archived pools broke them."""
    if (suite, scale) in _RANKS:
        return _RANKS[suite, scale]
    path = WORK / f"ranks-{suite}-{scale}.json"
    if path.exists():
        _RANKS[suite, scale] = json.loads(path.read_bytes())
        return _RANKS[suite, scale]
    row, matrix = vectors(suite)
    out = {}
    for lib in stores(suite, scale):
        ids = sorted(lib["facts"])
        mat = matrix[[row[text_id(lib["facts"][i])] for i in ids]]
        search = bm25(lib["facts"])
        for q in lib["queries"]:
            sims = mat @ matrix[row[text_id(q["q"])]]
            top = np.lexsort((np.arange(len(ids)), -sims))[:DEPTH]
            out[q["key"]] = dict(dense=[[ids[j], round(float(sims[j]), 5)] for j in top],
                                 sparse=[[k, round(s, 4)] for k, s in search(q["q"], DEPTH)], store=len(ids))
    path.write_bytes(json.dumps(out).encode())
    _RANKS[suite, scale] = out
    return out


def pool(r, dense, sparse):
    """Dense top *dense*, then BM25 top *sparse*, deduplicated: the order the archived wide pool has."""
    return list(dict.fromkeys([k for k, _ in r["dense"][:dense]] + [k for k, _ in r["sparse"][:sparse]]))


def fused(r, budget, k=60, weights=(1.0, 1.0)):
    """Reciprocal-rank fusion of the two lists, best *budget* (ties by document key)."""
    score = {}
    for w, name in zip(weights, ("dense", "sparse")):
        for n, (key, _) in enumerate(r[name], 1):
            score[key] = score.get(key, 0.0) + w / (k + n)
    return [key for key, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:budget]]


def order(ids, scores):
    """Raw score descending, ties by document key. *scores*: {doc: score}; unscored documents are an error."""
    return [i for _, i in sorted(((scores[i], i) for i in ids), key=lambda p: (-p[0], p[1]))]


def judge(suite, gold, shown):
    """One question's outcome for the bodies *shown* (already cut to what the reader would get)."""
    units = [unit(suite, c) for c in shown]
    found = len(set(units) & gold["targets"])
    first = next((n for n, u in enumerate(units, 1) if u in gold["targets"]), 0)
    return dict(hit1=int(first == 1), hit=int(first > 0), rr=1 / first if first else 0.0,
                full=int(found == len(gold["targets"])), found=found, extra=len(units) - found, shown=len(units),
                latest=int(bool(gold["latest"]) and unit(suite, gold["latest"]) in units))


def reach(suite, gold, ids):
    units = {unit(suite, c) for c in ids}
    return dict(hit=int(bool(gold["targets"] & units)), full=int(gold["targets"] <= units),
                inside=len(gold["targets"] & units))


def total(rows):
    keys = ("hit1", "hit", "full", "found", "extra", "shown", "latest")
    out = {k: sum(r[k] for r in rows) for k in keys}
    out["mrr"] = round(sum(r["rr"] for r in rows) / len(rows), 4) if rows else 0.0
    return dict(out, n=len(rows))


def paired(a, b, key="hit"):
    """Questions *a* wins and loses against *b* ({question: judged row}), with McNemar's exact p."""
    gained = sum(a[q][key] > b[q][key] for q in a)
    lost = sum(a[q][key] < b[q][key] for q in a)
    return dict(gained=gained, lost=lost, p=round(mcnemar(gained, lost), 4))


def cut(ids, scores, rule, value):
    """The bodies one display rule gives, best first, five at most."""
    ids = ids[:5]
    if rule == "fill":  # the best *value*, whatever they score
        return ids[:value]
    if rule == "floor":  # every one scoring at least *value*
        return [i for i in ids if scores[i] >= value]
    if rule == "first+floor":  # the best one always, the others from *value*
        return ids[:1] + [i for i in ids[1:] if scores[i] >= value]
    if rule == "gap":  # the best one, and the others within *value* of it
        return [i for i in ids if scores[i] >= scores[ids[0]] - value]
    if rule == "gap+floor":  # within value[0] of the best one, and never under value[1]
        return [i for i in ids if scores[i] >= max(scores[ids[0]] - value[0], value[1])]
    raise ValueError(rule)


def diverse(ids, scores, cos, weight, read=10):
    """Greedy re-selection of five out of the best *read*: each next body pays *weight* logits per unit of its
    highest cosine to a body already chosen (maximal marginal relevance)."""
    ids, chosen = list(ids[:read]), []
    while ids and len(chosen) < 5:
        best = max(ids, key=lambda i: (scores[i] - weight * max((cos(i, j) for j in chosen), default=0.0),
                                       -ids.index(i)))
        chosen.append(best)
        ids.remove(best)
    return chosen
