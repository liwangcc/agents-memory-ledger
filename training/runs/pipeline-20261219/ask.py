"""Write a request file for score.py: which (question, body) pairs a study step needs. Reads no gold except to
restrict a costly step to the labelled questions (the bodies asked about never depend on gold)."""
import argparse

from lab import pool, ranks, stores
from pipe import WORK, golds, save


def plain(suite, dense, sparse, scale=1, only_labelled=False):
    r = ranks(suite, scale)
    gold = golds()[suite] if only_labelled else None
    out = []
    for lib in stores(suite, scale):
        for q in lib["queries"]:
            if gold is not None and not gold[q["key"]]["targets"]:
                continue
            out.append(dict(q=q["key"], text=q["q"], v="plain",
                            docs=[[k, lib["facts"][k]] for k in pool(r[q["key"]], dense, sparse)]))
    return out


def context(seeds, dense=20, sparse=20, read=10, group="i2b-base"):
    """A second reading: the question with the *seeds* best bodies of the first reading attached (the product's
    own two-hop wording), asked of the next *read* bodies of that reading."""
    import importlib.util
    from lab import order
    from pipe import ROOT, cache
    spec = importlib.util.spec_from_file_location(
        "judged_recall", ROOT / "src/agents_memory_ledger/engine/semantic/judged_recall.py")
    product = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(product)
    have, out = cache(group), []
    for suite in ("locomo", "lme"):
        r = ranks(suite)
        for lib in stores(suite):
            for q in lib["queries"]:
                ids = pool(r[q["key"]], dense, sparse)
                ranked = order(ids, {i: have[(q["key"], i)] for i in ids})
                text = product.two_hop_query(q["q"], [dict(content=lib["facts"][i]) for i in ranked[:seeds]])
                out.append(dict(q=q["key"], text=text, v=f"ctx{seeds}@{dense}+{sparse}",
                                docs=[[k, lib["facts"][k]] for k in ranked[seeds:seeds + read]]))
    return out


def neighbours(keys, window, universe):
    """The bodies stored just before and after *keys* (LoCoMo turns of the same session), nearest first."""
    import re
    out = []
    for distance in range(1, window + 1):
        for k in keys:
            m = re.fullmatch(r"(\d+)\|D(\d+):(\d+)", k)
            for step in (-distance, distance):
                n = f"{m[1]}|D{m[2]}:{int(m[3]) + step}" if m else None
                if n in universe and n not in keys and n not in out:
                    out.append(n)
    return out


def near(window=2, seeds=5, dense=20, sparse=20, group="i2b-base", attached=True, only_labelled=False):
    """The neighbours of the first reading's best *seeds* bodies, asked plainly and with the two best attached."""
    import importlib.util
    from lab import order
    from pipe import ROOT, cache
    spec = importlib.util.spec_from_file_location(
        "judged_recall", ROOT / "src/agents_memory_ledger/engine/semantic/judged_recall.py")
    product = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(product)
    have, out, r = cache(group), [], ranks("locomo")
    gold = golds()["locomo"] if only_labelled else None
    for lib in stores("locomo"):
        for q in lib["queries"]:
            if gold is not None and not gold[q["key"]]["targets"]:
                continue
            ids = pool(r[q["key"]], dense, sparse)
            ranked = order(ids, {i: have[(q["key"], i)] for i in ids})
            docs = [[k, lib["facts"][k]] for k in neighbours(ranked[:seeds], window, lib["facts"]) if k not in ids]
            if docs:
                out.append(dict(q=q["key"], text=q["q"], v="plain", docs=docs))
            if docs and attached:
                out.append(dict(q=q["key"], v=f"ctx2@{dense}+{sparse}", docs=docs, text=product.two_hop_query(
                    q["q"], [dict(content=lib["facts"][i]) for i in ranked[:2]])))
    return out


def jdev():
    """The repository's multilingual development questions (258: Chinese, Russian, English asked of Russian or
    Chinese notes), each with the ten or so candidates the 2026-12-14 run kept for it."""
    from pipe import ROOT, load
    rows = load(ROOT / "benchmarks/results/scenario-v1/b1/jdev.json")
    return [dict(q="jdev/" + r["key"], text=r["q"], v="plain", docs=[[d["key"], d["doc"]] for d in r["docs"]])
            for r in rows if r["docs"]]


REQUESTS = {
    "jdev": jdev,
    "near2": near,
    "near40": lambda: near(dense=40, sparse=10, attached=False, only_labelled=True),
    "ctx1": lambda: context(1),
    "ctx2": lambda: context(2),
    "deep100": lambda: plain("locomo", 100, 100) + plain("lme", 100, 100),
    "d40": lambda: plain("locomo", 40, 40) + plain("lme", 40, 40),
    "d60": lambda: plain("locomo", 60, 60, only_labelled=True) + plain("lme", 60, 60),
    "d100b20": lambda: plain("locomo", 100, 20, only_labelled=True) + plain("lme", 100, 20),
    "d60b20": lambda: plain("locomo", 60, 20, only_labelled=True) + plain("lme", 60, 20),
    "d20": lambda: plain("locomo", 20, 20) + plain("lme", 20, 20),
    "x10": lambda: plain("locomo", 20, 20, scale=10),
    "x10d40": lambda: plain("locomo", 40, 40, scale=10, only_labelled=True),
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=sorted(REQUESTS))
    name = parser.parse_args().name
    request = REQUESTS[name]()
    save(WORK / f"request-{name}.json", request)
    print(name, "questions", len(request), "pairs", sum(len(r["docs"]) for r in request))
