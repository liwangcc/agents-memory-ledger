"""Score {id, q, doc} pairs with the 2B judge on this machine, the way long-20261221/remote_run.py does on the 3080.
Reads the base read-only, opens no store, leaves the installed service alone. Prints counts, never text.

    local_score.py <base|e2> <out.json> <pairs.json> [more pairs.json]     (inside WSL, see local_score.sh)

Writes {"<base|e2>": {id: raw strict logit}} into out.json beside whatever the other model already left there.
"""
import collections
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "src/agents_memory_ledger/engine/semantic")]


def main(tag, out, *inputs):
    import torch
    from recall_20261218 import BASE_2B
    import instinct

    adapter = ROOT / "models/instinct-2b/adapter-24l-e2.safetensors"
    pairs = [p for name in inputs for p in json.loads(Path(name).read_text(encoding="utf-8"))]
    asked = collections.defaultdict(list)
    for p in pairs:
        asked[p["q"]].append(p)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="local-score-") as work:
        os.environ.update(SEMANTIC_DB=str(Path(work) / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_DEVICE="cuda",
                          SEMANTIC_JUDGE_PROFILE="instinct-2b-bf16", SEMANTIC_LOG="", SEMANTIC_JUDGE_MODEL=str(BASE_2B),
                          SEMANTIC_JUDGE_ADAPTER=str(adapter) if tag == "e2" else "", SEMANTIC_KEEP_ADAPTER="",
                          SEMANTIC_KEEP_MODEL="")
        import managed_server as server

        window = server.STATE["window"] = instinct.BATCH["instinct-2b-bf16"]
        server.STATE["judge"] = (instinct.judge("instinct-2b-bf16", str(BASE_2B), str(adapter)) if tag == "e2"
                                 else instinct._compact(*instinct._load(str(BASE_2B)), [2083, 9405]))
        assert not Path(server.DB).exists(), "unexpected store access"
    print(tag, "loaded in", round(time.monotonic() - start, 1), "s; pairs", len(pairs), "questions", len(asked), flush=True)
    scores, tick = {}, time.monotonic()
    for n, (q, rows) in enumerate(asked.items(), 1):
        for at in range(0, len(rows), window):
            chunk = rows[at:at + window]
            got = server.judge_scores(q, [r["doc"] for r in chunk], "strict")["strict"]
            assert len(got) == len(chunk) and all(math.isfinite(x) for x in got), "bad scores"
            scores.update({r["id"]: x for r, x in zip(chunk, got)})
        if n % 50 == 0:
            print(tag, n, "of", len(asked), "questions,", len(scores), "pairs,", round(time.monotonic() - tick), "s", flush=True)
    assert len(scores) == len(pairs), "duplicate ids"
    out = Path(out)
    both = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    both[tag] = scores
    out.write_text(json.dumps(both, allow_nan=False), encoding="utf-8")
    print(tag, "done:", len(scores), "pairs in", round(time.monotonic() - tick), "s; peak MiB",
          round(torch.cuda.max_memory_allocated() / 2 ** 20), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
