"""Build public and repository retrieval probes in Windows temp after dev selection."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys
import tempfile

from score_20261218 import ROOT, OUT, LOCK, load, file_sha, require, save, fingerprint, verify_freeze

sys.path[:0] = [str(ROOT / "benchmarks"), str(ROOT / "src")]
BENCH = ROOT / "benchmarks"
TEMP = Path(tempfile.gettempdir())
INPUTS = TEMP / "ledger-eval-20261218/fixtures.json"
LOCO = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
PEERS = ("ledger", "mem0", "mem0-plus", "hindsight-local", "claudemem", "ledger-2b-int8", "ledger-2b-bf16")
SOURCES = {}


def archive(path, sha=None, lines=False):
    digest = file_sha(path)
    if sha:
        require(digest == sha, f"wrong fixture {path.name}")
    SOURCES[path.relative_to(ROOT if path.is_relative_to(ROOT) else TEMP).as_posix()] = digest
    if lines:
        return [json.loads(line) for line in path.read_bytes().splitlines()]
    return json.loads(path.read_bytes())


def index(facts):
    """Deterministic BM25. No trained encoder and no gold-derived filtering or boosting."""
    def tokens(text):
        return re.findall(r"[^\W_]+", text.casefold())

    n = len(facts)
    tf = {k: Counter(tokens(v)) for k, v in facts.items()}
    size = {k: sum(c.values()) for k, c in tf.items()}
    avg = sum(size.values()) / n
    postings = defaultdict(list)
    for key, bag in tf.items():
        for t, c in bag.items():
            postings[t].append((key, c))

    def search(query, limit):
        scores = Counter()
        for term in sorted(set(tokens(query))):
            hits = postings.get(term, ())
            idf = math.log1p((n - len(hits) + .5) / (len(hits) + .5))
            for key, c in hits:
                scores[key] += idf * c * 2.2 / (c + 1.2 * (.25 + .75 * size[key] / avg))
        return sorted(scores, key=lambda k: (-scores[k], k))[:limit]

    return search


def make(key, q, facts, pool, targets, *, lexical=(), nearest=None, **other):
    require(len(set(pool)) == len(pool) and set(pool) <= set(facts), "invalid candidate IDs")
    docs = [dict(key=k, doc=facts[k], addable=True, words=k in lexical,
                 rank=int(k != nearest) if nearest is not None else None, cos=None) for k in pool]
    return dict(key=key, q=q, docs=docs, ask=True, base=[], targets=sorted(set(targets)), **other)


def peer_path(mode, suite, number=0):
    base = ROOT / "results"
    if mode.startswith("ledger-2b"):
        base = base / "cross-local-2b-20261216/3080" / mode
    elif suite == "lme":
        base = base / "full-local"
    return base / (f"lme-{mode}.jsonl" if suite == "lme" else f"locomo-dated-{number}-{mode}.json")


def locomo():
    from locomo_local import prepare
    samples = archive(TEMP / "aml-locomo10.json", LOCO)
    rows = []
    for i, sample in enumerate(samples):
        fixture = prepare(sample)
        facts = {f["id"]: f["content"] for f in fixture["facts"]}
        search = index(facts)
        archived = {}
        for mode in ("bge", *PEERS):
            raw = archive(peer_path(mode, "locomo", i))
            require(raw.get("sha256", LOCO) == LOCO and raw.get("index", i) == i, "conversation drift")
            archived[mode] = {str(r["qid"]): r for r in raw["rows"]}
            require(len(archived[mode]) == len(fixture["queries"]) == len(raw["rows"]), "missing qids")
        for query in fixture["queries"]:
            k = query["id"]
            peers = {}
            for mode, refs in archived.items():
                a = refs[k]
                require(set(a["gold"]) == set(query["gold"]) and a["category"] == query["category"],
                        f"LoCoMo reference drift {i} {mode} {k}")
                peers[mode] = a["shown"][:5]
                require(set(peers[mode]) <= set(facts), f"unknown LoCoMo IDs {mode}")
            dense = peers["bge"]
            require(len(dense) == 5, "expected archived top five")
            sparse = search(query["text"], 5)
            peers["bm25"] = sparse
            pool = list(dict.fromkeys(dense + sparse))
            rows.append(make(f"{i}/{k}", query["text"], facts, pool, query["gold"], lexical=sparse,
                             nearest=dense[0], peers=peers, category=query["category"], dense=5))
    require(len(rows) == 1986, "wrong LoCoMo coverage")
    return rows


def longmemory():
    import lme_cases
    path = TEMP / "aml-cross12/longmemeval_s_cleaned.json"
    SOURCES[path.name] = lme_cases.SHA
    data = lme_cases.cases(path)
    peers = {}
    for mode in PEERS:
        raw = archive(peer_path(mode, "lme"), lines=True)
        peers[mode] = {x["qid"]: x for x in raw}
        require(len(raw) == len(peers[mode]) == len(data), "missing LME questions")
    rows = []
    for x in data:
        k, facts = x["qid"], x["facts"]
        prior = {mode: ref[k]["shown"][:5] for mode, ref in peers.items()}
        for mode, ids in prior.items():
            require(set(ids) <= set(facts) and peers[mode][k]["count"] == len(facts), f"LME drift {mode} {k}")
        pool = index(facts)(x["q"], 10)
        prior["bm25"] = pool[:5]
        rows.append(make(k, x["q"], facts, pool, [] if x["abstain"] else x["refs"], peers=prior,
                         latest=x["latest"], abstain=x["abstain"]))
    return rows


def precision():
    public = TEMP / "aml-new-20261218-pmb/fixtures"
    beliefs = archive(public / "beliefs.seed.json", "d6ae1c270faba0e8bf2bc0eb4527cd008d481c451a9cd557b5ab85f918fe33f3")
    cases = archive(public / "retrieval.cases.json", "6ab5a626356f4a6e947bee8e2e9a95af9ead7cfd58237e4aae6f02ae490db0ba")
    facts = {b["_id"]: " ".join(p for p in [b["canonical_name"], *(b.get("aliases") or []),
             b["content"], b.get("why_it_matters")] if p)
             for b in beliefs if b["user_id"] == "test-user" and not b.get("pinned")}
    raw = archive(ROOT / "results/precisionmembench-20261217/probe/judge-ledger.json")
    by_case = defaultdict(dict)
    for r in raw["rows"]:
        by_case[r["case"]][r["belief"]] = r
    out = []
    for x in cases:
        if x.get("userId") or not x["query"].strip() or (x.get("budget") or {}).get("maxBeliefs") == 0:
            continue
        k = x["caseId"]
        pairs = by_case[k]
        gold = x["expect"].get("relevantBeliefs", {})
        wanted = set(gold.get("shouldOnlyInclude") or gold.get("mustInclude") or []) & set(facts)
        require(set(pairs) == set(facts) and wanted == {i for i, r in pairs.items() if r["relevant"]},
                "PMB pool drift")
        pool = sorted(facts, key=lambda i: pairs[i]["rank"])
        row = make(k, x["query"], facts, pool, wanted, peers={"bge": pool[:5]}, category=x["category"])
        for d in row["docs"]:
            p = pairs[d["key"]]
            d.update(rank=p["rank"], cos=p["cos"])
        out.append(row)
    require(len(out) == 71 and len(facts) == 24 and sum(len(r["targets"]) for r in out) == 67, "PMB coverage")
    return out


def bundled():
    result = {}
    for name in ("synthetic", "synthetic-semantic", "synthetic-two-hop", "real-tasks"):
        pack = archive(BENCH / f"{name}.json")
        if name == "real-tasks":
            source = archive(BENCH / "synthetic-semantic.json")["facts"] + pack["extra_facts"]
            questions = [dict(id=t["id"], text=t["prompt"], targets=[t["target_fact"]]) for t in pack["tasks"]]
        else:
            source, questions = pack["facts"], pack["queries"]
        facts = {f["id"]: f["content"] + ("\nKeywords: " + ", ".join(f["keywords"])
                 if f.get("keywords") else "") for f in source}
        require(len(facts) == len(source), "ambiguous fixture")
        result[name] = []
        for x in questions:
            require(set(x.get("targets", [])) <= set(facts), "unknown target")
            result[name].append(make(x["id"], x["text"], facts, list(facts), x.get("targets", [])))
    return result


def build():
    verify_freeze()
    groups = dict(locomo=locomo(), lme=longmemory(), pmb=precision(), **bundled())
    for g, rows in groups.items():
        require(len({r["key"] for r in rows}) == len(rows), "duplicate question")
        print(g, len(rows), sum(len(r["docs"]) for r in rows), flush=True)
    meta = dict(frozen_sha256=file_sha(LOCK), sources=SOURCES, script_sha256=file_sha(Path(__file__)),
                fixtures={g: fingerprint(rows) for g, rows in groups.items()})
    if INPUTS.exists():
        require(load(INPUTS) == groups, "temporary input mismatch")
    else:
        save(INPUTS, groups)
    if (OUT / "fixtures.json").exists():
        require(load(OUT / "fixtures.json") == meta, "fixture drift")
    else:
        save(OUT / "fixtures.json", meta)
    print("FIXTURES READY", INPUTS)


if __name__ == "__main__":
    build()
