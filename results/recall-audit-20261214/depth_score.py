"""Isolated first-hop ablation. Hold each strict logit fixed as the candidate depth varies."""
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path

from agents_memory_ledger.engine.semantic import judged_recall as rule
from locomo_local import prepare
from shared_reader import source

DEPTHS = (5, 10, 20)


def candidates(row, depth):
    return [d for d in row["docs"] if d[0] in row["base"] or (row["ask"] and d[1] < depth)]


def decide(row, scores, depth):
    docs = candidates(row, depth)
    facts = [dict(fact_id=k, rank=r, cos=c, strict=scores[k]) for k, r, c, _, _ in docs]
    words = {d[0] for d in docs if d[3]}
    allowed = {d[0] for d in docs if d[4]}
    return rule.decide(facts, row["base"], words, row["ask"], .55, 7, allowed.__contains__)


def measure(service, batches):
    timings = []
    rng = random.Random(0)
    for i, queries, docs, rows in batches:
        for pos in rng.sample([j for j, x in enumerate(rows) if x["ask"]], 6):
            row = rows[pos]
            question = queries[row["qid"]]
            for k in rng.sample(DEPTHS, 3):
                selected = [docs[d[0]] for d in candidates(row, k)]
                start = time.perf_counter()
                scores = service.judge_scores(question, selected)["strict"]
                ms = (time.perf_counter() - start)*1000
                assert all(map(math.isfinite, scores))
                timings.append(dict(index=i, qid=row["qid"], k=k, n=len(selected), ms=round(ms, 3)))
    return timings


def run(service, samples, directory):
    batches = []
    for i, sample in enumerate(samples):
        fx = prepare(sample)
        docs = {f["id"]: service.judge_doc(f["content"], "keywords: " + f["id"]) for f in fx["facts"]}
        queries = {q["id"]: q["text"] for q in fx["queries"]}
        rows = json.loads((directory / f"inputs-{i}.json").read_bytes())
        assert list(queries) == [r["qid"] for r in rows]
        batches.append((i, queries, docs, rows))
    jobs = []
    for i, queries, docs, rows in batches:
        for row in rows:
            qid = row["qid"]
            prefix = service.pair_prefix(service._JUDGE_HEAD, service._JUDGE_READINGS["strict"], queries[qid])
            row["scores"] = {}
            for d in candidates(row, 20):
                jobs.append((prefix + docs[d[0]] + service._JUDGE_TAIL, row, d[0]))
    jobs.sort(key=lambda x: len(x[0]))
    print(len(jobs), "pairs", flush=True)
    start = time.perf_counter()
    for n in range(0, len(jobs), 32):
        batch = jobs[n:n+32]
        scores = service._judge_whole([item[0] for item in batch])
        for (_, row, fid), value in zip(batch, scores, strict=True):
            assert math.isfinite(value)
            row["scores"][fid] = value
        if n % 3200 == 0:
            print(n, round(time.perf_counter()-start, 2), flush=True)
    for i, _, _, rows in batches:
        (directory / f"scores-{i}.json").write_text(json.dumps(rows), encoding="utf8")
    timings = measure(service, batches)
    (Path(__file__).parent / "latency.json").write_text(json.dumps(timings, indent=1)+"\n", encoding="utf8")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(SEMANTIC_DB=str(Path(tmp) / "unused.sqlite"), SEMANTIC_STORE_ID="offline",
                          SEMANTIC_DEVICE="cuda", SEMANTIC_LOG="", SEMANTIC_KEEP_ADAPTER="",
                          SEMANTIC_JUDGE_MODEL=str(Path(sys.argv[2]) / "Qwen3-Reranker-0.6B"),
                          SEMANTIC_JUDGE_ADAPTER=str(Path("models/recall-lora/adapter.safetensors").resolve()))
        from agents_memory_ledger.engine.semantic import managed_server as service
        service.load_judge()
        assert service.STATE["judge"][-1] == "cuda"
        run(service, source(sys.argv[1]), Path(sys.argv[3]))
