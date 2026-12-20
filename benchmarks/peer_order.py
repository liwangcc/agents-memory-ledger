"""Reorder frozen Ledger results offline. No reader, model downloads or live memory."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean

from lme_cases import cases
from locomo_local import prepare

RESULTS = Path("results")
STRESS = RESULTS / "long-code-stress-20261212"


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected input: {path}")


def lexical(facts, questions):
    """SQLite BM25 on the complete bank, including terms outside Ledger's shortlist."""
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED, body, tokenize='porter unicode61')")
        db.executemany("INSERT INTO docs VALUES (?,?)", facts.items())
        for q in questions:
            terms = " OR ".join(f'"{w}"' for w in re.findall(r"\w+", q))
            yield dict(db.execute("SELECT id, -rank FROM docs WHERE docs MATCH ? ORDER BY rank, rowid", (terms,)))


def inputs(args):
    with (RESULTS / "full-local/queries.csv").open(encoding="utf-8-sig", newline="") as f:
        frozen = {(r["task"], int(r["index"]), r["qid"], r["mode"]): r for r in csv.DictReader(f)}

    def row(task, i, qid, q, facts, bm, latest=None):
        r = frozen[task, i, qid, "ledger"]
        dense = frozen[task, i, qid, "bge" if task == "locomo" else "mem0"]["shown"].split()
        return {
            "task": task,
            "index": i,
            "qid": qid,
            "question": q,
            "facts": facts,
            "bm": bm,
            "dense": dense,
            "gold": set(r["gold"].split()),
            "latest": latest,
            "cat": int(r["cat"]),
            "tokens": int(r["tokens"]),
            "base": r["shown"].split(),
            "tail": r["extra"].split(),
            "ptr": r["pointers"].split(),
        }

    checked(args.locomo, "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4")
    for i, sample in enumerate(json.loads(args.locomo.read_bytes())):
        fixture = prepare(sample)
        facts = {f["id"]: f["content"] for f in fixture["facts"]}
        queries = fixture["queries"]
        for q, bm in zip(queries, lexical(facts, (q["text"] for q in queries)), strict=True):
            item = row("locomo", i, q["id"], q["text"], facts, bm)
            assert set(q["gold"]) == item["gold"] and q["category"] == item["cat"]
            yield item
    for i, c in enumerate(cases(args.lme)):
        (bm,) = lexical(c["facts"], [c["q"]])
        item = row("lme", i, c["qid"], c["q"], c["facts"], bm, None if c["abstain"] else c["latest"])
        assert item["gold"] == (set() if c["abstain"] else set(c["refs"]))
        yield item
    facts = {f["id"]: f["text"] for f in json.loads((STRESS / "shared_memory_bank_60.json").read_bytes())["facts"]}
    cache = json.loads((STRESS / "retrieval_cache.json").read_bytes())["ledger"]
    for i, t in enumerate(json.loads((STRESS / "long_code_stress_30_unified.json").read_bytes())["tasks"]):
        yield {
            "task": "code",
            "index": i,
            "qid": t["id"],
            "question": t["prompt"],
            "facts": facts,
            "bm": {},
            "dense": [],
            "base": cache[t["id"]]["fact_ids"],
            "tail": [],
            "ptr": [],
            "gold": set(t["expected_fact_ids"]),
            "poison": set(t["poison_fact_ids"]),
            "latest": None,
            "cat": t["type"],
        }


def pools(r):
    base = r["base"]
    yield "same", base
    if r["task"] == "locomo":
        yield "tail", base + r["tail"]
        yield "pointer", base + r["tail"] + r["ptr"]
    if r["task"] != "code":
        yield "dense", base + r["dense"]
        yield "hybrid", base + r["dense"] + list(r["bm"])[:5]


def score(rows, model_dir):
    import torch
    from sentence_transformers import CrossEncoder

    checked(model_dir / "model.safetensors", "4a3b0d9a505dd9fe810bfa411e23a45c33d6c6d5801e1b680f390edea7db2782")
    checked(model_dir / "tokenizer.json", "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f")
    model = CrossEncoder(str(model_dir), local_files_only=True, activation_fn=torch.nn.Identity())
    pairs = []
    for r in rows:
        r["pool"] = list(dict.fromkeys(k for _, pool in pools(r) for k in pool))
        pairs.extend((r["question"], r["facts"][k]) for k in r["pool"])
    print(f"{len(pairs)} pairs on {model.device}", flush=True)
    scores = iter(model.predict(pairs, batch_size=32, show_progress_bar=False).tolist())
    for r in rows:
        r["hs"] = {k: next(scores) for k in r["pool"]}
        assert all(math.isfinite(s) for s in r["hs"].values())
    assert next(scores, None) is None


def orders(r):
    base = r["base"]
    yield "ledger", base
    if r["task"] != "code":
        yield "bm25", sorted(base, key=lambda k: -r["bm"].get(k, 0))
    for name, pool in pools(r):
        yield name, sorted(dict.fromkeys(pool), key=lambda k: -r["hs"][k])[: len(base)]


def prefix_lengths(facts, ids, tok):
    texts = ["\n".join(facts[k] for k in ids[:n]) for n in range(1, len(ids) + 1)]
    return [len(t.ids) for t in tok.encode_batch(texts, add_special_tokens=False)]


def fitting(lengths):
    return next((i for i, n in enumerate(lengths) if n > 192), len(lengths))


def measured(r, tok):
    # Freeze the fitting set *before* sorting. Joining the same texts in a different order
    # can change tokenization, so check the actual prefix again before accepting.
    base = r["base"]
    original = prefix_lengths(r["facts"], base, tok)
    k = fitting(original)
    locked = sorted(base[:k], key=lambda i: -r["hs"][i]) + base[k:]
    sizes = prefix_lengths(r["facts"], locked, tok)
    if fitting(sizes) != k:
        locked, sizes = base, original
    yield "locked192", locked, sizes
    for name, ids in orders(r):
        yield name, ids, original if ids == base else prefix_lengths(r["facts"], ids, tok)


def evaluate(rows, tokenizer):
    from tokenizers import Tokenizer

    checked(tokenizer, "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539")
    tok = Tokenizer.from_file(str(tokenizer))
    for r in rows:
        for name, ids, budget in measured(r, tok):
            assert len(set(ids)) == len(ids) == len(r["base"])
            cutoff = fitting(budget)
            tokens = budget[-1] if budget else 0
            if name == "ledger" and "tokens" in r:
                assert tokens == r["tokens"]
            ranked = [k.split("P")[0] for k in ids] if r["task"] == "lme" else ids
            gold = r["gold"]
            matches = set(ranked) & gold
            yield {
                "task": r["task"],
                "index": r["index"],
                "qid": r["qid"],
                "cat": r["cat"],
                "mode": name,
                "valid": int(bool(gold)),
                "shown": " ".join(ids),
                "tokens": tokens,
                "matched": len(matches),
                "first": int(bool(gold.intersection(ranked[:1]))),
                "hit": int(bool(matches)),
                "complete": int(bool(gold) and gold <= matches),
                "latest": int(r["latest"] in ranked),
                "hit192": int(bool(gold.intersection(ranked[:cutoff]))),
                "all192": int(bool(gold) and gold.issubset(ranked[:cutoff])),
                "poison_first": int(bool(r.get("poison", set()).intersection(ranked[:1]))),
            }


def summary(results):
    groups = defaultdict(list)
    for r in results:
        groups[r["task"], r["mode"]].append(r)
        if r["task"] == "locomo":
            if r["index"] > 0:
                groups["1-9", r["mode"]].append(r)
            groups[f"cat{r['cat']}", r["mode"]].append(r)
    for (group, mode), rows in groups.items():
        base = groups[group, "ledger"]
        assert [(r["index"], r["qid"]) for r in rows] == [(r["index"], r["qid"]) for r in base]
        line = {"group": group, "mode": mode, "n": len(rows), "tokens": round(mean(r["tokens"] for r in rows), 1)}
        for key in ("valid", "matched", "first", "hit", "complete", "hit192", "all192", "latest", "poison_first"):
            line[key] = sum(r[key] for r in rows)
        for key in ("first", "hit", "complete", "hit192", "latest"):
            line[key + "_lost"] = sum(r[key] < b[key] for r, b in zip(rows, base, strict=True))
        line["changed_set"] = sum(
            set(r["shown"].split()) != set(b["shown"].split()) for r, b in zip(rows, base, strict=True)
        )
        yield line


def write(path, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = buf.getvalue().encode("utf8")
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("locomo", "lme", "model", "tokenizer", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    rows = list(inputs(args))
    assert len(rows) == 2118
    score(rows, args.model)
    results = list(evaluate(rows, args.tokenizer / "tokenizer.json"))
    args.output.mkdir(exist_ok=True, parents=True)
    write(args.output / "by-query.csv.gz", results)
    write(args.output / "order.csv", list(summary(results)))
