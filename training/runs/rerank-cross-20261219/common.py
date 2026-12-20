"""Paths, hashing and gold-free inputs shared by the 2026-12-19 reranker cross-evaluation."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "results/rerank-cross-20261219"
PLAN = OUT / "plan.json"
WORK = HERE / "work"  # public benchmark text for the wide pool. Git-ignored, never part of the report.
TEMP = Path(os.environ.get("RERANK_TEMP") or tempfile.gettempdir())
FIXTURES = TEMP / "ledger-eval-20261218/fixtures.json"
WIDE = WORK / "wide.json"
VENDOR = ROOT.parent / "hermes-optimization/vendor/models"
HS = TEMP / "aml-cross12/hs-rerank-1"
Q06 = VENDOR / "qwen3-reranker-0.6b"
Q06_LORA = ROOT / "training/runs/judge-q3r-0.6b-20261218-1/epoch-3"
I2B = TEMP.parent / "ledger-eval/instinct-2b-37e8252"
I2B_LORA = ROOT / "training/runs/judge-instinct-2b-20261218-1/epoch-3/instinct.safetensors"
BGE = VENDOR / "bge-m3"
SUITES = ("locomo", "lme")
GROUPS = ("hs", "q06-lora", "i2b-base", "i2b-lora")
EXTRA = ("hs-date",)  # sensitivity arm, never one of the four compared groups
CODE = ("common.py", "infer.py", "pool.py", "metrics.py", "lock.py", "run.sh")
MICROBATCH, WARMUP, TOP, PILOT, DEPTH = 10, 3, 5, 20, 20


def require(ok, message):
    if not ok:
        raise SystemExit("STOP: " + message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True, allow_nan=False).encode() + b"\n")


def qid(suite, key):
    """Anonymous and stable. Sorting by it is the pilot's stable hash order."""
    return hashlib.sha256(f"{suite}/{key}".encode()).hexdigest()[:16]


def code_hashes():
    return {name: sha(HERE / name) for name in CODE}


def rows(stage):
    """Only the query and the candidate bodies leave this function. Gold, question types and peers stay behind."""
    plan = load(PLAN)
    if stage == "wide":
        require(sha(WIDE) == load(OUT / "pools/wide.json")["text_sha256"], "wide pool text changed")
        source = WIDE
    else:
        require(sha(FIXTURES) == plan["inputs"]["fixtures_file_sha256"], "fixture file changed")
        source = FIXTURES
    groups = load(source)
    out = {}
    for suite in SUITES:
        batch = [dict(qid=qid(suite, r["key"]), q=r["q"], docs=[(d["key"], d["doc"]) for d in r["docs"]])
                 for r in groups[suite]]
        require(len({r["qid"] for r in batch}) == len(batch), "question hash collision")
        out[suite] = sorted(batch, key=lambda r: r["qid"])[:PILOT] if stage == "pilot" else batch
    return out
