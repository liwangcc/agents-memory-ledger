"""Replay LoCoMo on frozen Ledger prefixes. Re-score with one local recall adapter, without training."""

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path

from locomo_local import prepare
from peer_order import checked, fitting, prefix_lengths, write


def frozen(data, tokenizer):
    from tokenizers import Tokenizer

    checked(data, "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4")
    checked(tokenizer, "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539")
    tok = Tokenizer.from_file(str(tokenizer))
    with Path("results/full-local/queries.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = {
            (int(r["index"]), r["qid"]): r
            for r in csv.DictReader(stream)
            if r["task"] == "locomo" and r["mode"] == "ledger"
        }
    assert len(records) == 1986
    for i, sample in enumerate(json.loads(data.read_bytes())):
        fixture = prepare(sample)
        facts = {f["id"]: f["content"] for f in fixture["facts"]}
        for q in fixture["queries"]:
            r = records.pop((i, q["id"]))
            ids = r["shown"].split()
            sizes = prefix_lengths(facts, ids, tok)
            assert (sizes[-1] if sizes else 0) == int(r["tokens"])
            assert set(r["gold"].split()) == set(q["gold"])
            yield i, q, facts, ids, fitting(sizes), tok
    assert not records


def score(service, rows):
    texts = []
    for _, q, facts, ids, k, _ in rows:
        if k > 1:
            prefix = service.pair_prefix(service._JUDGE_HEAD, service._JUDGE_READINGS["strict"], q["text"])
            texts.extend(prefix + facts[x] + service._JUDGE_TAIL for x in ids[:k])
    scores = [None] * len(texts)
    order = sorted(range(len(texts)), key=lambda j: len(texts[j]))
    for start in range(0, len(order), 16):
        batch = order[start : start + 16]
        for j, v in zip(batch, service._judge_whole([texts[x] for x in batch]), strict=True):
            assert math.isfinite(v)
            scores[j] = v
    return iter(scores)


def evaluate(rows, scores):
    for i, q, facts, ids, k, tok in rows:
        current, gaps = ids, {}
        if k > 1:
            gaps = {x: next(scores) for x in ids[:k]}
            candidate = sorted(ids[:k], key=lambda x: -gaps[x]) + ids[k:]
            if fitting(prefix_lengths(facts, candidate, tok)) == k:
                current = candidate
        assert set(current[:k]) == set(ids[:k]) and current[k:] == ids[k:]
        gold = set(q["gold"])
        yield {
            "index": i,
            "qid": q["id"],
            "valid": int(bool(gold)),
            "k": k,
            "base": " ".join(ids),
            "shown": " ".join(current),
            "strict": json.dumps(gaps, separators=(",", ":")),
            "before": int(bool(gold.intersection(ids[:1]))),
            "after": int(bool(gold.intersection(current[:1]))),
            "hit192": int(bool(gold.intersection(current[:k]))),
        }
    assert next(scores, None) is None


def run(args, tmp):
    # Load only the local scoring function. No HTTP listener, embedding model, or access to a live store.
    os.environ.update(
        SEMANTIC_DB=str(tmp / "unused.sqlite"),
        SEMANTIC_STORE_ID="offline",
        SEMANTIC_DEVICE="cuda",
        SEMANTIC_JUDGE_MODEL=str(args.base.resolve()),
        SEMANTIC_JUDGE_ADAPTER=str(args.adapter.resolve()),
        SEMANTIC_KEEP_ADAPTER="",
        SEMANTIC_LOG="",
    )
    from agents_memory_ledger.engine.semantic import managed_server as service

    rows = list(frozen(args.locomo, args.tokenizer / "tokenizer.json"))
    service.load_judge()
    if service.STATE["judge"] is None or service.STATE["judge"][-1] != "cuda":
        raise RuntimeError("local CUDA judge required")
    results = list(evaluate(rows, score(service, rows)))
    valid = [r for r in results if r["valid"]]
    totals = Counter()
    for r in valid:
        totals.update(
            {
                "before": r["before"],
                "after": r["after"],
                "won": r["after"] > r["before"],
                "lost": r["before"] > r["after"],
                "changed": r["base"] != r["shown"],
                "hit192": r["hit192"],
            }
        )
    assert (len(valid), totals["before"], totals["hit192"]) == (1527, 842, 1099)
    weights = args.adapter / "adapter_model.safetensors" if args.adapter.is_dir() else args.adapter
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    print(json.dumps(dict(adapter_sha256=digest, valid=len(valid), **totals)))
    write(args.output, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("locomo", "tokenizer", "base", "adapter", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a new output file")
    with tempfile.TemporaryDirectory() as folder:
        run(args, Path(folder))
