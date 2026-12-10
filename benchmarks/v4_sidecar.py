"""Measure two frozen adapters on one native Windows sidecar base and BGE-M3, using synthetic dev data."""

import argparse
from contextlib import closing, contextmanager
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import platform
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time

import numpy as np
import torch
from peft import PeftModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
import train
from v4_data import check_base, file_sha


@contextmanager
def process_memory():
    import win32pdh as pdh

    paths = pdh.ExpandCounterPath(rf"\GPU Process Memory(pid_{os.getpid()}_*)\Dedicated Usage")
    if not paths:
        raise RuntimeError("No WDDM GPU Process Memory instance for the measurement PID")
    query = pdh.OpenQuery()
    try:
        counters = [pdh.AddCounter(query, path) for path in paths]
        samples, failures = [], []
        done = threading.Event()

        def sample():
            pdh.CollectQueryData(query)
            samples.append(sum(pdh.GetFormattedCounterValue(c, pdh.PDH_FMT_LARGE)[1] for c in counters))

        def poll():
            try:
                while not done.wait(0.025):
                    sample()
            except Exception as exc:
                failures.append(exc)

        sample()
        watcher = threading.Thread(target=poll)
        watcher.start()
        try:
            yield samples
        finally:
            done.set()
            watcher.join()
            sample()
        if failures:
            raise failures[0]
    finally:
        pdh.CloseQuery(query)


def smi_process():
    csv = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"], text=True
    )
    for line in csv.splitlines():
        pid, value = line.split(",", 1)
        if pid.strip() == str(os.getpid()):
            return value.strip()
    raise RuntimeError("nvidia-smi did not list the benchmark PID")


def score_batch(model, answers, task, batch):
    with torch.inference_mode():
        logits = train.lora.last_logits(model, answers, [r.ids for r in batch])[:, answers.ids]
        values = logits.softmax(-1)[:, 1] if task == "keep" else logits[:, 1] - logits[:, 0]
    return values.tolist()


def switched_scores(base, paths, answers, race, side):
    batches, singles = {}, {}
    from v4_data import TextRows
    keep_texts = {}
    for task, path in paths.items():
        meta = json.loads((path / "manifest.json").read_bytes())
        if (meta["task"], meta["recipe"], meta["status"]) != (task, "v4", "complete"):
            raise ValueError(f"Expected a frozen v4 {task} adapter")
        if file_sha(path / "adapter_model.safetensors") != meta["adapter_sha256"]:
            raise ValueError(f"Frozen {task} adapter weights changed")
        rows, _ = train.dataset(task, answers, race, "v4", meta["data_round"])
        dev = [r for r in rows if r.dev][:100]
        size = meta["hyperparameters"]["micro_batch"]
        batches[task] = [dev[i:i + size] for i in range(0, len(dev), size)]
        if task == "keep":
            text_rows, _ = train.dataset(task, TextRows(answers.prefix, answers.suffix), race, "v4", meta["data_round"])
            keep_texts = {r.key: r.ids[0] for r in text_rows if r.dev}
        model = PeftModel.from_pretrained(train.lora.load_base(base), path, local_files_only=True).eval()
        singles[task] = [s for b in batches[task] for s in score_batch(model, answers, task, b)]
        del model, rows
        gc.collect()
        torch.cuda.empty_cache()

    shared = PeftModel.from_pretrained(train.lora.load_base(base), paths["keep"], adapter_name="keep",
                                       local_files_only=True).eval()
    shared.load_adapter(paths["judge"], adapter_name="judge", local_files_only=True)
    shared.eval()
    side.STATE["judge"] = (answers.tokenizer, shared, answers.ids[1], answers.ids[0], "cuda")
    scores = {task: [] for task in paths}
    for i in range(max(map(len, batches.values()))):
        for task in paths:
            if i < len(batches[task]):
                batch = batches[task][i]
                with side.LOCK:
                    if task == "keep":
                        values = side.keep_scores([keep_texts[r.key] for r in batch], task)
                    else:
                        shared.set_adapter(task)
                        values = score_batch(shared, answers, task, batch)
                    scores[task].extend(values)
    report = {}
    for task in paths:
        diff = np.abs(np.array(scores[task]) - singles[task])
        if len(diff) != 100 or not np.isfinite(diff).all():
            raise ValueError(f"Invalid {task} scores")
        report[task] = {"n": len(diff), "max_abs": float(diff.max()), "passed": bool(diff.max() <= 0.001)}
    return shared, report


def measure(args, temp):
    from agents_memory_ledger.config import engine_settings, load
    from agents_memory_ledger.engine.holographic import _ENTITY_FACTS, _PREFETCH_FACTS, embeddings

    # Load only the config. The sidecar reads a private synthetic SQLite file and cache.
    cfg = load(None)
    meaning = embeddings.settings_from(engine_settings(cfg))
    embedding = cfg.file(cfg.values["models"]["embedding"]["model"])
    os.environ.update(SEMANTIC_DB=str(temp / "dev.db"), SEMANTIC_STORE_ID="v4-dev",
                      SEMANTIC_CACHE=str(temp / "cache"), SEMANTIC_MODEL=str(embedding), SEMANTIC_DEVICE="cuda")
    import managed_server as side
    import judged_recall

    check_base(args.base)
    answers = train.lora.adapter_answers(args.base, args.keep)
    paths = {"keep": args.keep, "judge": args.judge}
    model, consistency = switched_scores(args.base, paths, answers, args.recall_race, side)
    report = dict(platform=platform.platform(), device=torch.cuda.get_device_name(), versions=train.versions(),
                  pid=os.getpid(), consistency=consistency, tolerance=0.001,
                  adapters={task: file_sha(path / "adapter_model.safetensors") for task, path in paths.items()})
    if not all(v["passed"] for v in consistency.values()):
        return report

    lib = json.loads((args.recall_race / "finetune/data/lib_10.json").read_bytes())
    with closing(sqlite3.connect(side.DB)) as db, db:
        db.execute("CREATE TABLE facts(fact_id INTEGER PRIMARY KEY, content TEXT, tags TEXT, trust_score REAL)")
        db.executemany("INSERT INTO facts VALUES(?, ?, ?, 1.0)",
                       ((i, content, "keywords: " + ", ".join(kw)) for i, (_, content, kw) in enumerate(lib["facts"], 1)))
    side.load_model()
    side.sync()
    nearest = side.JUDGE_NEAREST["cuda"]
    block = _PREFETCH_FACTS + _ENTITY_FACTS + (meaning.recall_facts if meaning else 0)
    calls = []
    for _, query, _ in lib["msgs"]:
        vec = side.STATE["model"].encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        # Disjoint block IDs and nearest IDs exercise the actual strict-reading maximum.
        ids = sorted(side.STATE["vecs"], key=lambda i: float(side.STATE["vecs"][i] @ vec))[:block]
        calls.append((query, ids))
    times = []
    torch.cuda.reset_peak_memory_stats()
    with process_memory() as samples:
        for i, (query, ids) in enumerate(calls):
            torch.cuda.synchronize()
            start = time.perf_counter()
            with side.LOCK:
                model.set_adapter("judge")
                rows, _ = side.rank_and_judge(query, ids, judged_recall.TOP_K, cfg.values["recall"]["min_trust"])
            torch.cuda.synchronize()
            elapsed = 1000 * (time.perf_counter() - start)
            if sum("strict" in r for r in rows) != block + nearest:
                raise ValueError("The maximum strict batch was not exercised")
            if i >= 6:
                times.append(elapsed)
        smi = smi_process()
    report.update(embedding=str(embedding), embedding_dtype=str(next(side.STATE["model"].parameters()).dtype),
                  data="lib_10", max_batch=dict(lexical=_PREFETCH_FACTS, entity=_ENTITY_FACTS, meaning=block -
                                               _PREFETCH_FACTS - _ENTITY_FACTS, nearest=nearest, pairs=block + nearest),
                  latency_ms=dict(n=len(times), warmups=6, p50=float(np.percentile(times, 50)),
                                  p95=float(np.percentile(times, 95))),
                  torch_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  torch_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                  nvidia_smi_pid_used_gpu_memory=smi, wddm_pid_dedicated_peak_mib=max(samples) / 2**20,
                  wddm_samples=len(samples), wddm_sample_interval_ms=25)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("keep", type=Path)
    parser.add_argument("judge", type=Path)
    parser.add_argument("--recall-race", type=Path, default=ROOT.parent / "hermes-optimization/memory/recall-race")
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        report = measure(args, Path(work))
    out = args.judge / "results" / f"dual-adapter-{datetime.now():%Y%m%d-%H%M%S}.json"
    with out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(out, report)
    if not all(r["passed"] for r in report["consistency"].values()):
        raise SystemExit("Dual-adapter score mismatch")
