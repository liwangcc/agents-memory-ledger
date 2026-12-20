"""Service-side expansion of the first-stage pool (2026-12-19 evening, the user's idea): the service widens the
search itself, the judge still reads every added body against the question as asked.

  keys  - a second keyword round: the rarest shared words of the first reading's best bodies, searched again
  table - a general word-association table (nearest words by their own BGE-M3 vector) applied to the question

`expand.py reach` needs no model. `expand.py request` writes work/request-expand.json for score.py;
`expand.py replay` reads the scores back. LoCoMo only: its bodies carry no keyword field, so "keywords" are the
words of a body that 2 to CAP bodies of the store share."""
import argparse
from collections import Counter
import re
import sys

from lab import cut, judge, order, paired, pool, ranks, reach, total
from pipe import OUT, WORK, bm25, cache, golds, libraries, save

CAP = 30  # a word more bodies than this share is not a keyword
SUITE, GROUP = "locomo", "i2b-base"
_SYNONYMS = {}


def tokens(text):
    return re.findall(r"[^\W_]+", text.casefold())


class Store:
    def __init__(self, lib):
        self.facts = lib["facts"]
        self.search = bm25(lib["facts"])
        self.df = Counter(t for v in lib["facts"].values() for t in set(tokens(v)))

    def keywords(self, key, asked, k):
        """The *k* rarest words of a body that other bodies share and the question did not use."""
        words = {t for t in tokens(self.facts[key])
                 if len(t) > 2 and not t.isdigit() and t not in asked and 2 <= self.df[t] <= CAP}
        return sorted(words, key=lambda t: (self.df[t], t))[:k]

    def keys(self, question, seeds, have, k, take):
        """Second keyword round: the best *take* bodies for the seeds' keywords that the pool lacks."""
        asked = set(tokens(question))
        words = sorted({w for s in seeds for w in self.keywords(s, asked, k)})
        return [i for i, _ in self.search(" ".join(words), take + len(have)) if i not in have][:take]

    def table(self, question, have, take, relations):
        """The question with the table's words for each of its words (only words this store has), searched again."""
        asked = set(tokens(question))
        more = sorted({w for t in asked for w in synonyms(t, relations) if w in self.df} - asked)
        if not more:
            return []
        return [i for i, _ in self.search(" ".join(sorted(asked) + more), take + len(have)) if i not in have][:take]


def vocabulary():
    words = set()
    for lib in libraries()[SUITE]:
        for text in list(lib["facts"].values()) + [q["q"] for q in lib["queries"]]:
            words.update(t for t in tokens(text) if len(t) > 2 and not t.isdigit())
    return sorted(words)


def embed():
    """BGE-M3 vectors of single words (WSL, CUDA): the raw material of the association table. WordNet was the
    first choice; its download was refused behind the proxy, and this needs nothing from the network."""
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from common import BGE  # rerank-cross
    words = vocabulary()
    model = SentenceTransformer(str(BGE), device="cuda", local_files_only=True)
    vectors = model.encode(words, normalize_embeddings=True, batch_size=256, show_progress_bar=False)
    np.savez(WORK / "vectors-words.npz", words=np.array(words), vectors=vectors.astype(np.float32))
    print("WORDS", vectors.shape)


def synonyms(word, relations):
    """The table: the *most* words whose own vector is within cosine *least* of this word's. relations=(least, most)."""
    if "words" not in _SYNONYMS:
        import numpy as np
        data = np.load(WORK / "vectors-words.npz")
        _SYNONYMS["words"] = data["words"].tolist()
        _SYNONYMS["row"] = {w: n for n, w in enumerate(_SYNONYMS["words"])}
        _SYNONYMS["matrix"] = data["vectors"]
    if (word, relations) not in _SYNONYMS:
        least, most = relations
        row, words, matrix = _SYNONYMS["row"], _SYNONYMS["words"], _SYNONYMS["matrix"]
        out = []
        if word in row:
            sims = matrix @ matrix[row[word]]
            out = [words[j] for j in (-sims).argsort()[1:most + 1] if sims[j] >= least]
        _SYNONYMS[word, relations] = out
    return _SYNONYMS[word, relations]


VARIANTS = {  # name: (kind, arguments). Seeds are the first reading's best bodies.
    "keys s2 k3 +5": ("keys", dict(seeds=2, k=3, take=5)),
    "keys s5 k3 +5": ("keys", dict(seeds=5, k=3, take=5)),
    "keys s5 k3 +10": ("keys", dict(seeds=5, k=3, take=10)),
    "keys s5 k5 +10": ("keys", dict(seeds=5, k=5, take=10)),
    "table .80x3 +10": ("table", dict(take=10, relations=(.80, 3))),
    "table .70x5 +5": ("table", dict(take=5, relations=(.70, 5))),
    "table .70x5 +10": ("table", dict(take=10, relations=(.70, 5))),
    "table .60x10 +10": ("table", dict(take=10, relations=(.60, 10))),
}


def setting(dense, sparse, variants):
    """{variant: {question: added bodies}} and the first reading {question: ranked pool}, labelled questions."""
    gold, r, have = golds()[SUITE], ranks(SUITE), cache(GROUP)
    ranked, added = {}, {name: {} for name in variants}
    for lib in libraries()[SUITE]:
        store = Store(lib)
        for q in lib["queries"]:
            key = q["key"]
            if not gold[key]["targets"]:
                continue
            ids = pool(r[key], dense, sparse)
            ranked[key] = order(ids, {i: have[(key, i)] for i in ids})
            for name in variants:
                kind, a = VARIANTS[name]
                added[name][key] = (store.keys(q["q"], ranked[key][:a["seeds"]], set(ids), a["k"], a["take"])
                                    if kind == "keys" else store.table(q["q"], set(ids), a["take"], a["relations"]))
    return gold, ranked, added


def reach_table(dense, sparse, variants):
    """Before any reading: how many questions get evidence into the pool, against the same pairs spent on depth."""
    gold, ranked, added = setting(dense, sparse, variants)
    r, ids = ranks(SUITE), sorted(ranked)
    base = sum(reach(SUITE, gold[q], ranked[q])["hit"] for q in ids)
    rows = []
    for name in variants:
        got = [reach(SUITE, gold[q], ranked[q] + added[name][q]) for q in ids]
        pairs = sum(len(added[name][q]) for q in ids) / len(ids)
        deeper = [reach(SUITE, gold[q], pool(r[q], dense + round(pairs), sparse)) for q in ids]  # a little generous
        rows.append(dict(name=name, pairs=round(pairs, 1), hit=sum(g["hit"] for g in got),
                         full=sum(g["full"] for g in got), inside=sum(g["inside"] for g in got),
                         changed=sum(bool(added[name][q]) for q in ids), deeper_hit=sum(g["hit"] for g in deeper),
                         deeper_full=sum(g["full"] for g in deeper)))
    print(f"\n{SUITE} dense {dense} + bm25 {sparse}: {len(ids)} labelled questions, {base} with evidence in the pool")
    print("variant | more pairs | questions changed | evidence in pool | all of it | same pairs as depth: in pool | all")
    for x in rows:
        print(" | ".join(str(x[k]) for k in ("name", "pairs", "changed", "hit", "full", "deeper_hit", "deeper_full")))
    return dict(dense=dense, sparse=sparse, base=base, rows=rows)


def request(dense, sparse, variants):
    gold, ranked, added = setting(dense, sparse, variants)
    text = {q["key"]: (q["q"], lib["facts"]) for lib in libraries()[SUITE] for q in lib["queries"]}
    out = []
    for q in sorted(ranked):
        docs = list(dict.fromkeys(i for name in variants for i in added[name][q]))
        if docs:
            out.append(dict(q=q, text=text[q][0], v="plain", docs=[[i, text[q][1][i]] for i in docs]))
    return out


def replay(dense, sparse, variants, gap=3.0, floor=-2.5):
    """After the reading: the best five, and what the product's display rule gives."""
    gold, ranked, added = setting(dense, sparse, variants)
    have, ids, rows = cache(GROUP), sorted(ranked), []

    def add(name, more):
        five, shown = {}, {}
        for q in ids:
            pool_ = ranked[q] + more[q]
            scores = {i: have[(q, i)] for i in pool_}
            best = order(pool_, scores)
            five[q] = judge(SUITE, gold[q], best[:5])
            shown[q] = judge(SUITE, gold[q], cut(best, scores, "gap+floor", (gap, floor)))
        rows.append(dict(name=name, pairs=round(sum(len(more[q]) for q in ids) / len(ids), 1),
                         five=total(list(five.values())), shown=total(list(shown.values()))))
        return five, shown

    base = add("pool alone", {q: [] for q in ids})
    for name in variants:
        if any((q, i) not in have for q in ids for i in added[name][q]):
            print("not scored yet:", name)
            continue
        got = add(name, added[name])
        rows[-1].update(five_vs_pool=paired(got[0], base[0]), shown_vs_pool=paired(got[1], base[1]),
                        full_vs_pool=paired(got[1], base[1], "full"))
    print(f"\n{SUITE} {GROUP}, dense {dense} + bm25 {sparse}, display rule gap {gap} floor {floor}")
    print("variant | more pairs | five: hit | full | shown: hit | full | extra bodies | shown hit vs pool")
    for x in rows:
        print(" | ".join(str(v) for v in (x["name"], x["pairs"], x["five"]["hit"], x["five"]["full"],
                                          x["shown"]["hit"], x["shown"]["full"], x["shown"]["extra"],
                                          x.get("shown_vs_pool", ""))))
    return dict(dense=dense, sparse=sparse, gap=gap, floor=floor, rows=rows)


def combine(dense, sparse, variants, gap=3.0, floor=-2.5):
    """The two expansions against the same pairs spent on depth, against stored neighbours, and stacked."""
    from ask import neighbours
    names = ["keys s5 k3 +10", "table .70x5 +10"]
    gold, ranked, added = setting(dense, sparse, names)
    have, ids, r = cache(GROUP), sorted(ranked), ranks(SUITE)
    facts = {q["key"]: lib["facts"] for lib in libraries()[SUITE] for q in lib["queries"]}
    near = {q: [i for i in neighbours(ranked[q][:5], 2, facts[q]) if i not in ranked[q]] for q in ids}
    pools = {"pool alone": lambda q: ranked[q],
             f"deeper dense {dense + 10}": lambda q: pool(r[q], dense + 10, sparse),
             "keys": lambda q: ranked[q] + added[names[0]][q],
             "table": lambda q: ranked[q] + added[names[1]][q],
             "keys + table": lambda q: ranked[q] + added[names[0]][q] + added[names[1]][q],
             "neighbours": lambda q: ranked[q] + near[q],
             "keys + neighbours": lambda q: ranked[q] + added[names[0]][q] + near[q],
             "keys + table + neighbours": lambda q: ranked[q] + added[names[0]][q] + added[names[1]][q] + near[q]}
    rows, shown = [], {}
    for name, pool_of in pools.items():
        five, shown[name] = {}, {}
        for q in ids:
            ids_ = list(dict.fromkeys(pool_of(q)))
            scores = {i: have[(q, i)] for i in ids_}
            best = order(ids_, scores)
            five[q] = judge(SUITE, gold[q], best[:5])
            shown[name][q] = judge(SUITE, gold[q], cut(best, scores, "gap+floor", (gap, floor)))
        rows.append(dict(name=name, pairs=round(sum(len(set(pool_of(q))) for q in ids) / len(ids), 1),
                         reach=sum(reach(SUITE, gold[q], pool_of(q))["hit"] for q in ids),
                         five=total(list(five.values())), shown=total(list(shown[name].values()))))
    for x in rows:
        x.update(vs_pool=paired(shown[x["name"]], shown["pool alone"]),
                 full_vs_pool=paired(shown[x["name"]], shown["pool alone"], "full"),
                 vs_deeper=paired(shown[x["name"]], shown[f"deeper dense {dense + 10}"]))
    print(f"\n{SUITE} {GROUP}, dense {dense} + bm25 {sparse}, display rule gap {gap} floor {floor}")
    print("pool | pairs read | evidence in pool | five: hit | full | shown: hit | full | extra bodies | vs pool | vs deeper")
    for x in rows:
        print(" | ".join(str(v) for v in (x["name"], x["pairs"], x["reach"], x["five"]["hit"], x["five"]["full"],
                                          x["shown"]["hit"], x["shown"]["full"], x["shown"]["extra"],
                                          x["vs_pool"], x["vs_deeper"])))
    return dict(dense=dense, sparse=sparse, gap=gap, floor=floor, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["embed", "reach", "request", "replay", "combine"])
    parser.add_argument("--kind", choices=["keys", "table", "all"], default="all")
    args = parser.parse_args()
    variants = [n for n, (kind, _) in VARIANTS.items() if args.kind in ("all", kind)]
    if args.step in ("request", "replay"):  # the weaker settings of the reach table were not read by the judge
        variants = [n for n in variants if n in ("keys s2 k3 +5", "keys s5 k3 +10", "keys s5 k5 +10", "table .70x5 +10")]
    pools = ((20, 20), (40, 10))  # the study's reference pool, and the one the product builds for these stores
    if args.step == "embed":
        embed()
    elif args.step == "request":
        merged = {}  # one row a question: the two pools ask for many of the same bodies
        for d, s in pools:
            for r in request(d, s, variants):
                merged.setdefault(r["q"], dict(r, docs=[]))["docs"] += r["docs"]
        rows = [dict(r, docs=[list(p) for p in dict.fromkeys(map(tuple, r["docs"]))]) for r in merged.values()]
        save(WORK / "request-expand.json", rows)
        print("questions", len(rows), "pairs", sum(len(r["docs"]) for r in rows))
    else:
        step = dict(reach=reach_table, replay=replay, combine=combine)[args.step]
        save(OUT / "tables" / f"expand-{args.step}-{args.kind}.json", [step(d, s, variants) for d, s in pools])


if __name__ == "__main__":
    sys.exit(main())
