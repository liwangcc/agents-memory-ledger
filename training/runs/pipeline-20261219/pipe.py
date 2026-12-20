"""Shared paths, libraries, gold and the score cache of the 2026-12-19 recall pipeline study.

Builds on training/runs/rerank-cross-20261219: the same public libraries (its work/corpus.json), the same model
loaders and the same raw-score ordering. Nothing here loads a model.
"""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CROSS = ROOT / "training/runs/rerank-cross-20261219"
CROSS_OUT = ROOT / "results/rerank-cross-20261219"
OUT = ROOT / "results/pipeline-20261219"
WORK = HERE / "work"  # public benchmark text, vectors and raw scores. Git-ignored.
CORPUS = CROSS / "work/corpus.json"
SCORES = WORK / "scores.jsonl"  # append-only: one line per scored (group, variant, question, document)
SUITES = ("locomo", "lme")
SCALES = {1: [[i] for i in range(10)], 2: [[i, i + 1] for i in range(0, 10, 2)],
          5: [list(range(5)), list(range(5, 10))], 10: [list(range(10))]}

sys.path.insert(0, str(CROSS))


def load(path):
    return json.loads(Path(path).read_bytes())


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True, allow_nan=False).encode() + b"\n")


def text_id(text):
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def libraries():
    """{suite: [library]}; a library is {"facts": {doc key: text}, "queries": [{"key", "q"}]}.

    LoCoMo document keys carry their conversation ("3|D1:4"), so merged stores keep them apart."""
    raw, out = load(CORPUS), {}
    out["locomo"] = [dict(facts={f"{i}|{k}": v for k, v in lib["facts"].items()},
                          queries=[dict(key=q["key"], q=q["q"]) for q in lib["queries"]])
                     for i, lib in enumerate(raw["locomo"])]
    out["lme"] = [dict(facts=dict(lib["facts"]), queries=[dict(key=q["key"], q=q["q"]) for q in lib["queries"]])
                  for lib in raw["lme"]]
    return out


def merged(libs, group):
    """One store out of several LoCoMo conversations."""
    facts, queries = {}, []
    for i in group:
        facts.update(libs[i]["facts"])
        queries += libs[i]["queries"]
    return dict(facts=facts, queries=queries)


def bm25(facts):
    """training/fixtures_20261218.index, returning the scores too. No stemming, no gold."""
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
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]

    return search


def unit(suite, key):
    """A LongMemEval slice S#T#P# is evidence for its turn S#T#."""
    return key.split("P", 1)[0] if suite == "lme" else key


def golds():
    """{suite: {question key: {"targets": set of document units, "latest", "abstain", "category", "conv", "peers"}}}.

    The only reader of gold. LoCoMo targets get the conversation prefix the document keys carry."""
    from common import FIXTURES  # rerank-cross: the 2026-12-18 fixture file with targets and peers
    out = {}
    for suite in SUITES:
        out[suite] = {}
        for r in load(FIXTURES)[suite]:
            conv = r["key"].split("/")[0] if suite == "locomo" else None
            pre = f"{conv}|" if suite == "locomo" else ""
            empty = bool(r.get("abstain"))
            out[suite][r["key"]] = dict(
                targets={pre + t for t in r["targets"]}, abstain=empty, category=r.get("category"), conv=conv,
                latest=None if empty or not r.get("latest") else pre + r["latest"],
                # what each archived system showed for this question in December, five at most
                peers={name: [pre + i for i in shown] for name, shown in (r.get("peers") or {}).items()})
    return out


def cache(group, variant="plain"):
    """{(question key, document key): raw score} of one model and one way of asking."""
    out = {}
    if SCORES.exists():
        with SCORES.open(encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # a line cut off when a run was killed
                    continue
                if r["g"] == group and r["v"] == variant:
                    for k, s in zip(r["d"], r["s"]):
                        out[(r["q"], k)] = s
    return out
