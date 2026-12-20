"""Score a request file with one reranker and append the raw scores to the cache (WSL, CUDA, one model a process).

A request is a JSON list of {"q": question key, "text": what the model is asked, "v": variant, "docs": [[doc key,
body]]}. Pairs the cache already holds are skipped unless --again, so a killed run resumes where it stopped. Every
question is flushed as it is scored. Never reads gold."""
import argparse
import json
import math
import time

import torch

from pipe import SCORES, WORK, cache, load
from infer import hindsight, ledger  # noqa: E402 - rerank-cross: the same loaders and kernels

MICROBATCH = 10


# Judges loaded the way the sidecar loads them (profile, adapter under the repository): the ones the product runs.
# i2b-e2-int8 is what a default install recalls with; q06-daily what an install from before 2B recalls with.
PRODUCT = {"q06-daily": ("standard", "models/recall-lora/adapter.safetensors"),
           "i2b-e2-int8": ("instinct-2b-int8", "models/instinct-2b/adapter-24l-e2.safetensors"),
           "i2b-e2-bf16": ("instinct-2b-bf16", "models/instinct-2b/adapter-24l-e2.safetensors"),
           "i2b-e3-int8": ("instinct-2b-int8", "training/runs/judge-instinct-2b-20261218-1/epoch-3/instinct.safetensors")}


def product(group):
    import os
    import sys
    import tempfile
    from pathlib import Path
    from common import I2B, Q06, ROOT, sha
    profile, adapter = PRODUCT[group]
    adapter = ROOT / adapter
    os.environ.update(SEMANTIC_DB=str(Path(tempfile.mkdtemp(prefix="pipeline-")) / "unused.sqlite"),
                      SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="", SEMANTIC_DEVICE="cuda",
                      SEMANTIC_JUDGE_PROFILE=profile, SEMANTIC_JUDGE_MODEL=str(Q06 if profile == "standard" else I2B),
                      SEMANTIC_JUDGE_ADAPTER=str(adapter), SEMANTIC_KEEP_ADAPTER="", SEMANTIC_KEEP_MODEL="")
    sys.path.insert(0, str(ROOT / "src/agents_memory_ledger/engine/semantic"))
    import managed_server as server
    server.load_judge()
    assert server.STATE["judge"] is not None and server.STATE["judge_adapter_sha256"] == sha(adapter)
    return (lambda q, docs: server.judge_scores(q, docs)["strict"]), dict(
        dtype=str(next(server.STATE["judge"][1].parameters()).dtype), profile=profile, adapter_sha256=sha(adapter))


def main(group, name, again):
    request = load(WORK / f"request-{name}.json")
    done = {} if again else {v: cache(group, v) for v in {r["v"] for r in request}}
    todo = []
    for r in request:
        docs = [(k, d) for k, d in r["docs"] if again or (r["q"], k) not in done[r["v"]]]
        if docs:
            todo.append(dict(r, docs=docs))
    pairs = sum(len(r["docs"]) for r in todo)
    print(group, name, "questions", len(todo), "pairs", pairs, flush=True)
    if not todo:
        return
    if group in PRODUCT:
        score, receipt = product(group)
    else:
        score, _, receipt, _ = hindsight(group == "hs-date") if group.startswith("hs") else ledger(group)
    tag = f"{name}/again" if again else name
    started, seen = time.perf_counter(), 0
    with SCORES.open("a", encoding="utf-8") as out, (WORK / f"timing-{name}-{group}.jsonl").open("a") as clock:
        for n, r in enumerate(todo, 1):
            bodies = [d for _, d in r["docs"]]
            torch.cuda.synchronize()
            t = time.perf_counter()
            values = [v for i in range(0, len(bodies), MICROBATCH) for v in score(r["text"], bodies[i:i + MICROBATCH])]
            torch.cuda.synchronize()
            took = time.perf_counter() - t
            assert len(values) == len(bodies) and all(math.isfinite(v) for v in values)
            out.write(json.dumps(dict(g=group, v=r["v"] + ("/again" if again else ""), q=r["q"],
                                      d=[k for k, _ in r["docs"]], s=values, src=tag)) + "\n")
            out.flush()
            clock.write(json.dumps(dict(q=r["q"], v=r["v"], pairs=len(bodies), s=round(took, 4))) + "\n")
            seen += len(bodies)
            if n % 200 == 0:
                rate = seen / (time.perf_counter() - started)
                print(n, "/", len(todo), f"{rate:.1f} pairs/s", f"left {(pairs - seen) / rate / 60:.1f} min", flush=True)
    print("DONE", group, name, "pairs", seen, f"{time.perf_counter() - started:.0f}s",
          "peak reserved MiB", round(torch.cuda.max_memory_reserved() / 2**20), receipt.get("dtype"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["hs", "q06-lora", "i2b-base", "i2b-lora", *PRODUCT])
    parser.add_argument("name")
    parser.add_argument("--again", action="store_true")
    args = parser.parse_args()
    main(args.group, args.name, args.again)
