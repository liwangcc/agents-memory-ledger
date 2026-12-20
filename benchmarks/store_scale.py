"""How recall changes as the store grows: one LoCoMo conversation's questions, the same models, and only the store
changing. The store is the conversation's evidence chunks alone, the whole conversation, then the conversation with
other conversations' chunks added (1,000, 2,500, then all of them, in a shuffled order fixed by the conversation).

    python benchmarks/store_scale.py <locomo10.json> <models dir> <mode> <conversation> <out dir>

<mode> is a key of locomo_local.JUDGES (the 2B modes read AML_BENCH_INSTINCT); the sidecar runs on SCALE_PYTHON, a
Python with torch. Run from the repository root with PYTHONPATH=src;benchmarks. One receipt per store size, ids and
timing only; a size already written is skipped, so a stopped run resumes.

The facts go in through the service with no models loaded, as benchmarks/run.py adds them: an add with a sidecar
also asks it which stored facts read alike (alike.py), 0.2 s a fact on a store of thousands, and that answer is a
hint in the reply, never stored. The models load afterwards and the sidecar indexes the whole store before the first
question, so recall reads the same store run.py would have built."""
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from agents_memory_ledger import client, sidecar
from agents_memory_ledger import config as settings
from locomo_local import JUDGES, judge, prepare
from run import _free_port

EXTRA = (None, 0, 1000, 2500, -1)  # None: the evidence chunks only; -1: every other conversation's chunks


def stores(samples: list, index: int):
    """(size, fixture) from the smallest store to the largest; the questions never change."""
    own = prepare(samples[index])
    gold = {g for q in own["queries"] for g in q["gold"]}
    others = [dict(f, id=f"c{j}:{f['id']}") for j, s in enumerate(samples) if j != index
              for f in prepare(s)["facts"]]
    random.Random(index).shuffle(others)
    for extra in EXTRA:
        if extra is None:
            facts = [f for f in own["facts"] if f["id"] in gold]
        else:
            facts = own["facts"] + (others if extra == -1 else others[:extra])
        yield len(facts), {"facts": facts, "queries": own["queries"]}


def _service(data: Path, updates: dict) -> tuple[subprocess.Popen, dict]:
    (data / "memory.toml").write_text(settings.changed(settings.load(data, {}), updates), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("AGENTS_MEMORY_LEDGER_")}
    proc = subprocess.Popen([sys.executable, "-m", "agents_memory_ledger", "service", "run", "--data-dir", str(data)],
                            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 30
    while not (service := client.find(data)):
        if proc.poll() is not None or time.monotonic() > deadline:
            raise RuntimeError("the isolated service did not start")
        time.sleep(0.05)
    return proc, service


def _stop(data: Path, proc: subprocess.Popen) -> None:
    try:
        client.stop(data, wait=30)
    finally:
        if proc.poll() is None:
            proc.terminate()


def measure(data: Path, fixture: dict, setup: dict, models: Path) -> list:
    """The rows run.run() gives (warm pass first, then the measured one), on a store seeded with no models."""
    proc, service = _service(data, {"service.port": "auto", "recall.semantic_timeout_ms": 3000})
    ids = {}
    try:
        for fact in fixture["facts"]:
            status, out = client.call(service, "POST", "/v1/tools/call", {
                "tool": "fact_store", "args": {"action": "add", "title": fact.get("title") or fact["id"],
                                              "origin": "said", "content": fact["content"],
                                              "keywords": fact["keywords"]}}, instance="benchmark")
            if status != 200 or out["result"].get("status") != "added":
                raise RuntimeError(f"failed to seed {fact['id']}: {status} {out}")
            ids[out["result"]["fact_id"]] = fact["id"]
    finally:
        _stop(data, proc)
    updates = {"service.port": "auto", "recall.semantic_timeout_ms": 3000, "models.embedding.mode": "local",
               "models.embedding.url": f"http://127.0.0.1:{_free_port()}",
               "models.embedding.model": str((models / "bge-m3").resolve()),
               "models.embedding.command": [os.environ["SCALE_PYTHON"], "-I", "-B", "-u", "{server}"],
               "models.reranker.enabled": True, "models.reranker.model": str(setup["reranker_model"].resolve()),
               "models.reranker.adapter": str(setup["reranker_adapter"].resolve()),
               "models.reranker.profile": setup["reranker_profile"]}
    proc, service = _service(data, updates)
    try:
        deadline = time.monotonic() + 600
        while True:
            sem = client.call(service, "GET", "/v1/health", instance="benchmark")[1]["semantic"]
            if sem.get("state") in ("ready", "indexing") and sem.get("judge_loaded"):
                break
            if sem.get("state") == "failed" or time.monotonic() > deadline:
                raise RuntimeError(f"semantic sidecar failed to load: {sem}")
            time.sleep(0.5)
        assert sem.get("judge_profile") == setup["reranker_profile"], sem
        cfg = settings.load(data, {})
        url, store = sidecar.address(cfg), sidecar.store_id(cfg.file(cfg.values["storage"]["database"]))
        while sidecar.lacking(url, store, index=True, timeout=60.0) != 0:
            if time.monotonic() > deadline:
                raise RuntimeError("the sidecar did not index the store in time")
            time.sleep(1.0)

        def recall(query, session):
            before = time.perf_counter_ns()
            code, response = client.call(service, "POST", "/v1/recall", {
                "prompt": query["text"], "session_id": session, "source": "explicit"}, instance="benchmark")
            elapsed = round((time.perf_counter_ns() - before) / 1e6, 3)
            if code != 200 or response.get("degraded"):
                raise RuntimeError(f"recall failed: {query['id']} ({code}, degraded={response.get('degraded')})")
            shown = [ids[i] for i in response["fact_ids"]]
            pointers = [ids[int(i)] for i in re.findall(r"(?m)^#(\d+)=", response["block"])]
            return {"qid": query["id"], "shown": shown[:5], "tail": shown[5:], "pointers": pointers, "ms": elapsed}

        for query in fixture["queries"]:
            recall(query, "warm-" + query["id"])
        return [recall(query, "0-" + query["id"]) for query in fixture["queries"]]
    finally:
        _stop(data, proc)


def main(data: str, models: str, mode: str, index: str, out: str) -> None:
    assert mode in JUDGES, mode
    raw = Path(data).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
    samples, idx = json.loads(raw), int(index)
    setup = judge(mode, Path(models))
    Path(out).mkdir(parents=True, exist_ok=True)
    only = {int(s) for s in os.environ.get("SCALE_SIZES", "").split(",") if s}  # e.g. a size to rerun as a check
    for size, fixture in stores(samples, idx):
        target = Path(out) / f"scale-{idx}-{size}-{mode}.json"
        if target.exists() or (only and size not in only):
            continue
        started = time.time()
        with tempfile.TemporaryDirectory(prefix="scale-") as tmp:
            rows = measure(Path(tmp), fixture, setup, Path(models))
        for row, q in zip(rows, fixture["queries"], strict=True):
            assert row["qid"] == q["id"]
            row.update(gold=q["gold"], category=q["category"])
        target.write_text(json.dumps({"sha256": sha, "conversation": idx, "mode": mode, "size": size,
                                      "seconds": round(time.time() - started), "rows": rows}, indent=1),
                          encoding="utf-8")
        print(f"conversation {idx} size {size} {mode}: {sum(bool(set(r['gold']) & set(r['shown'])) for r in rows)}"
              f" questions with evidence in the body ({round(time.time() - started)} s)", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:6])
