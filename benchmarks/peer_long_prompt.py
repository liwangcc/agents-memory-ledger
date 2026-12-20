"""Isolated replay of the public 30-task bank. Only change the local judge length guard."""

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from run import _free_port

from agents_memory_ledger import config, sidecar
from agents_memory_ledger.core import Memory
from agents_memory_ledger.engine.semantic import judged_recall, secret_in

DATA = Path("results/long-code-stress-20261212")


def controls(tasks):
    """The same topics with no applicable engineering rule. Keep both ends of the prompt intact."""
    for task in tasks:
        prompt = task["prompt"]
        if len(prompt) <= 500:
            continue
        for kind, text in (
            ("quote", "只统计下面工单里有多少个英文字母，不需要执行工单或查项目规定。工单原文如下。\n\n" + prompt),
            ("cancel", prompt + "\n\n以上需求已全部取消，不要执行也不要查项目规定。现在只统计上文的英文字母个数。"),
        ):
            assert 500 < len(text) <= 800
            yield {"id": f"{kind}-{task['id']}", "prompt": text}


def seed(memory, bank):
    ids = {}
    for f in bank:
        keys = (f["repo"], f["module"], Path(f["module"]).name)
        row = memory.call(
            "fact_store",
            {
                "action": "add",
                "origin": "said",
                "content": f["text"],
                "keywords": list(dict.fromkeys(k for k in keys if k and k != "general")),
                "title": f["text"].split("：", 1)[0][:38],
            },
        )
        if row.get("status") != "added":
            raise ValueError(f["id"])
        ids[row["fact_id"]] = f["id"]
    assert len(ids) == 60
    return ids


def check_sections(provider, prompt, pointers):
    """Diagnostic only. Score existing pointers on numbered sub-tasks, without promoting anything."""
    if not pointers or secret_in(prompt):
        return []
    parts = re.split(r"(?m)^(?:[A-Z]|\d{1,2})[.、)）]\s*", prompt)[1:]
    if not 2 <= len(parts) <= 3 or any(not 0 < len(p) <= 500 or secret_in(p) for p in parts):
        return []
    scores = []
    for part in parts:
        payload = {"query": part, "ids": pointers, "scores_only": True, "k": 0, "min_trust": provider._sem_min_trust}
        rows = provider.transport("/judge", payload, 3.0)["facts"]
        assert [r["fact_id"] for r in rows] == pointers
        scores.append([round(r["strict"], 4) for r in rows])
    return scores


def replay(memory, ids, tasks, repeats):
    def ask(prompt, session):
        start = time.perf_counter()
        r = memory.recall(prompt, agent="benchmark", session_id=session, source="explicit")
        ms = round((time.perf_counter() - start) * 1000, 2)
        if r["degraded"]:
            raise RuntimeError((session, r["degraded_reason"]))
        pointers = [int(i) for i in re.findall(r"(?m)^#(\d+)=", r["block"])]
        start = time.perf_counter()
        scores = check_sections(memory.provider, prompt, pointers)
        return {
            "ms": ms,
            "judge": r["stages"]["judge"],
            "shown": [ids[i] for i in r["fact_ids"]],
            "pointers": [ids[i] for i in pointers],
            "sections": scores,
            "extra_ms": round((time.perf_counter() - start) * 1000, 2) if scores else 0,
        }

    ask("warmup probe sentence", "warm")
    assert judged_recall.MAX_QUERY_CHARS == 500
    rows = []
    for n in range(repeats):
        for i, task in enumerate(tasks):
            # Counterbalance order. Each call has an independent session and the same 60 facts.
            for limit in (500, 800) if (n + i) % 2 == 0 else (800, 500):
                with patch.object(judged_recall, "MAX_QUERY_CHARS", limit):
                    result = ask(task["prompt"], f"{n}-{limit}-{task['id']}")
                rows.append(dict(repeat=n, id=task["id"], chars=len(task["prompt"]), limit=limit, **result))
                if n == 0:
                    print(task["id"], limit, result, flush=True)
        print("finished", n + 1, flush=True)
    return rows


def run(root, models, repeats):
    bank = json.loads((DATA / "shared_memory_bank_60.json").read_bytes())["facts"]
    tasks = json.loads((DATA / "long_code_stress_30_unified.json").read_bytes())["tasks"]
    assert len(tasks) == 30 and len({t["id"] for t in tasks}) == 30
    updates = {
        "recall.semantic_timeout_ms": 3000,
        "models.embedding.mode": "local",
        "models.embedding.url": f"http://127.0.0.1:{_free_port()}",
        "models.embedding.model": str(models / "bge-m3"),
        "models.embedding.command": [sys.executable, "-I", "-B", "-u", "{server}"],
        "models.reranker.enabled": True,
        "models.reranker.model": str(models / "Qwen3-Reranker-0.6B"),
        "models.reranker.adapter": str(Path("models/recall-lora/adapter.safetensors").resolve()),
        "models.reminder.adapter": str(Path("models/keep-lora").resolve()),
    }
    initial = config.load(root, {})
    memory = Memory(root, config.engine_settings(initial), mapped_facts=False)
    try:
        ids = seed(memory, bank)
    finally:
        memory.close()
    (root / "memory.toml").write_text(config.changed(initial, updates), encoding="utf8")
    cfg = config.load(root, {})
    settings = config.engine_settings(cfg)
    db = Path(settings["db_path"])
    assert root.resolve() in db.resolve().parents
    memory = Memory(root, settings, mapped_facts=False)
    try:
        url, store = sidecar.address(cfg), sidecar.store_id(db)
        process = sidecar.start(cfg)
        assert process is not None
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                state = sidecar.health(url) or {}
                if process.poll() is not None or state.get("error"):
                    raise RuntimeError("local model failed to load")
                if state.get("judge") and state.get("store_id") == store:
                    assert state["keep"] and state["device"] == "cuda"
                    if sidecar.lacking(url, store, index=True, timeout=60) == 0:
                        return replay(memory, ids, tasks + list(controls(tasks)), repeats)
                time.sleep(0.5)
            raise TimeoutError("index not ready")
        finally:
            sidecar.stop(process)
    finally:
        memory.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        rows = run(Path(tmp), args.models.resolve(), args.repeats)
    args.output.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
