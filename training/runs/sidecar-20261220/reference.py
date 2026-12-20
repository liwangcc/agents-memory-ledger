"""Pre-change reference scores and INT8 calibration inputs. Put e0b41aa's semantic/*.py in work/original."""
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path[:0] = [str(WORK / "original"), str(HERE.parent / "pipeline-20261219")]
from pipe import ROOT, WORK as PIPE, load, save
from common import I2B, rows, sha

PROFILE = "instinct-2b-" + sys.argv[1]
ADAPTER = ROOT / "models/instinct-2b/adapter-24l-e2.safetensors"
BARE = sys.argv[2] == "base"
os.environ.update(SEMANTIC_DB=str(WORK / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                  SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE=PROFILE, SEMANTIC_JUDGE_MODEL=str(I2B),
                  SEMANTIC_JUDGE_ADAPTER=str(ADAPTER), SEMANTIC_KEEP_ADAPTER="", SEMANTIC_KEEP_MODEL="")
import instinct
import managed_server as server
import torch

pins = load(ROOT / "training/recall/scenario-v1/profile-replay-20261218.json")["current"]
for filename in ("instinct.py", "managed_server.py"):
    assert sha(WORK / "original" / filename) == pins["src/agents_memory_ledger/engine/semantic/" + filename]

if BARE:
    instinct._validate(I2B, ADAPTER)
    model, tok = instinct._load(I2B)
    if PROFILE.endswith("int8"):
        layers = [k for k, v in model.named_modules() if k.startswith("model.layers.")
                  and isinstance(v, torch.nn.Linear) and v.out_features >= 128]
        assert len(layers) == 150
        for k in layers:
            model.set_submodule(k, instinct.Int8Linear(model.get_submodule(k)))
    server.STATE.update(judge=instinct._compact(model, tok, [2083, 9405]), window=instinct.BATCH[PROFILE])
else:
    server.load_judge()
    assert server.STATE["judge_adapter_sha256"] == sha(ADAPTER)

def score(q, docs):
    return server.judge_scores(q, docs)["strict"]


pilot = {r["qid"]: score(r["q"], [v for _, v in r["docs"]]) for batch in rows("pilot").values() for r in batch}
name = f"{PROFILE}-{sys.argv[2]}"
save(WORK / (name + ".json"), pilot)
print(name, sum(map(len, pilot.values())), "pilot pairs", torch.cuda.max_memory_allocated() / 2**20)
if BARE and PROFILE.endswith("int8"):
    request = PIPE / "request-d20.json"
    assert sha(request) == "15470392f8e6217731a7b3deb294da12e7d2418b39f8bb4c1fc55491940e276e"
    todo = load(request)
    path = WORK / "int8.jsonl"
    done = {json.loads(line)["q"] for line in path.read_bytes().splitlines()} if path.exists() else set()
    print("calibration", len(todo), sum(len(r["docs"]) for r in todo), "pairs")
    start = time.monotonic()
    with path.open("a", encoding="utf-8") as out:
        for n, r in enumerate(todo, 1):
            if r["q"] in done:
                continue
            docs = [d for _, d in r["docs"]]
            values = [x for i in range(0, len(docs), 10) for x in score(r["text"], docs[i:i+10])]
            assert len(values) == len(docs) and all(map(math.isfinite, values))
            out.write(json.dumps(dict(q=r["q"], scores=dict(zip((k for k, _ in r["docs"]), values)))) + "\n")
            out.flush()
            if n % 100 == 0 or n == len(todo):
                print("calibration", n, len(todo), round(time.monotonic()-start, 1), "s")
