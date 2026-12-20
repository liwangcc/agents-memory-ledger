"""Experiment 2's shared pool: same-library BGE-M3 top 20 then BM25 top 20, deduplicated by record ID.

corpus (Windows .venv) rebuilds each library's bodies and BM25 ranks. dense (WSL) adds the BGE-M3 ranks.
Neither step keeps or looks at gold.
"""
import argparse
import sys

from common import BGE, DEPTH, FIXTURES, OUT, ROOT, SUITES, TEMP, WIDE, WORK, load, qid, require, save, sha


def corpus():
    sys.path[:0] = [str(ROOT / "training"), str(ROOT / "benchmarks"), str(ROOT / "src")]
    import fixtures_20261218 as frozen
    import lme_cases
    from locomo_local import prepare

    fixed = {s: {r["key"]: r for r in load(FIXTURES)[s]} for s in SUITES}

    def entry(suite, key, text, facts):
        """The 2026-12-18 pool must fall out of the same bodies and the same BM25, or the libraries drifted."""
        ref = fixed[suite][key]
        ids = [d["key"] for d in ref["docs"]]
        sparse = frozen.index(facts)(text, DEPTH)
        dense5 = ids[:5] if suite == "locomo" else None
        expected = list(dict.fromkeys(dense5 + sparse[:5])) if dense5 else sparse[:10]
        require(text == ref["q"] and ids == expected and all(facts[d["key"]] == d["doc"] for d in ref["docs"]),
                f"{suite} library drift")
        return dict(key=key, q=text, sparse=sparse, dense5=dense5)

    path = TEMP / "aml-locomo10.json"
    require(sha(path) == frozen.LOCO, "wrong LoCoMo file")
    out = {s: [] for s in SUITES}
    for i, sample in enumerate(load(path)):
        fixture = prepare(sample)
        facts = {f["id"]: f["content"] for f in fixture["facts"]}
        out["locomo"].append(dict(facts=facts, queries=[entry("locomo", f"{i}/{q['id']}", q["text"], facts)
                                                        for q in fixture["queries"]]))
    for x in lme_cases.cases(TEMP / "aml-cross12/longmemeval_s_cleaned.json"):
        out["lme"].append(dict(facts=x["facts"], queries=[entry("lme", x["qid"], x["q"], x["facts"])]))
    for s in SUITES:
        require(sum(len(lib["queries"]) for lib in out[s]) == len(fixed[s]), "missing questions")
        print(s, "libraries", len(out[s]), "bodies", sum(len(lib["facts"]) for lib in out[s]), flush=True)
    save(WORK / "corpus.json", out)
    print("CORPUS READY")


def dense():
    import numpy as np
    from sentence_transformers import SentenceTransformer

    require(not WIDE.exists(), "wide pool exists")
    libraries = load(WORK / "corpus.json")
    # FP32 and batch 8, as benchmarks/locomo_local.py mode bge built the archived dense top five.
    model = SentenceTransformer(str(BGE), device="cuda", local_files_only=True)
    wide, pools, stats = {}, {}, {}
    for suite in SUITES:
        cache, wide[suite], pools[suite] = {}, [], {}
        same = inside = compared = 0
        for n, lib in enumerate(libraries[suite], 1):
            ids = sorted(lib["facts"])
            new = [t for t in dict.fromkeys(lib["facts"].values()) if t not in cache]
            if new:
                cache.update(zip(new, model.encode(new, normalize_embeddings=True, batch_size=8,
                                                   show_progress_bar=False)))
            vectors = np.stack([cache[lib["facts"][i]] for i in ids])
            for query in lib["queries"]:
                sims = vectors @ model.encode(query["q"], normalize_embeddings=True)
                top = [ids[j] for j in np.lexsort((np.arange(len(ids)), -sims))[:DEPTH]]  # ties by record ID
                if query["dense5"]:
                    compared += 1
                    same += top[:5] == query["dense5"]
                    inside += set(query["dense5"]) <= set(top)
                pool = list(dict.fromkeys(top + query["sparse"]))
                wide[suite].append(dict(key=query["key"], q=query["q"],
                                        docs=[dict(key=k, doc=lib["facts"][k]) for k in pool]))
                pools[suite][qid(suite, query["key"])] = pool
            if n % 20 == 0:
                print(suite, n, "/", len(libraries[suite]), flush=True)
        sizes = [len(p) for p in pools[suite].values()]
        stats[suite] = dict(questions=len(sizes), pairs=sum(sizes), min=min(sizes), max=max(sizes),
                            embedded=len(cache), archived_dense5_compared=compared,
                            archived_dense5_identical=int(same), archived_dense5_inside_top20=int(inside))
        print(suite, stats[suite], flush=True)
    save(WIDE, wide)
    save(OUT / "pools/wide.json", dict(pools=pools, stats=stats, text_sha256=sha(WIDE),
                                       corpus_sha256=sha(WORK / "corpus.json"), builder_sha256=sha(__file__),
                                       dense=dict(model="bge-m3", dtype="float32", batch=8, depth=DEPTH)))
    print("WIDE POOL READY", sha(OUT / "pools/wide.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["corpus", "dense"])
    {"corpus": corpus, "dense": dense}[parser.parse_args().step]()
