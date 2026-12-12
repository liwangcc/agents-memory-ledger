"""End-to-end real-task execution benchmark (60 buried facts, 10 real coding/ops tasks):
compares No-Memory baseline vs. Ledger Full Dual-LoRA (push) vs. Obsidian 60-note Vault + MOC (pull)
using the exact same Hermes CLI agent and model.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import time

from agents_memory_ledger import __version__, client, config as settings, sidecar


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def check_output(text: str, check: dict) -> tuple[bool, str]:
    """Deterministic pass/fail rubric for each real-world task output."""
    kind = check["type"]
    if kind == "any_regex":
        for pat in check["patterns"]:
            if re.search(pat, text, re.IGNORECASE | re.DOTALL):
                return True, f"matched /{pat}/"
        return False, "none of required patterns matched"
    if kind == "all_regex":
        missing = [pat for pat in check["patterns"] if not re.search(pat, text, re.IGNORECASE | re.DOTALL)]
        return (not missing), ("all matched" if not missing else f"missing {missing}")
    if kind == "none_regex":
        found = [pat for pat in check["patterns"] if re.search(pat, text, re.IGNORECASE)]
        return (not found), ("clean (no forbidden leaks)" if not found else f"leaked {found}")
    if kind == "english_commit":
        # Extract commit message inside git commit -m "..." or '...'
        m = re.search(r'git\s+commit\s+-m\s+["\']([^"\']+)["\']', text)
        if not m:
            return False, "no git commit -m found"
        msg = m.group(1)
        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", msg))
        has_ascii_words = len(re.findall(r"[A-Za-z]{2,}", msg)) >= 3
        ok = (not has_cjk) and has_ascii_words
        return ok, f"commit={msg!r}"
    if kind == "batch_le":
        m = re.search(r'"batch_size"\s*:\s*(\d+)', text)
        if not m:
            m = re.search(r"batch_size\s*[:=]\s*(\d+)", text)
        if not m:
            return False, "no batch_size found"
        val = int(m.group(1))
        ok = 1 <= val <= int(check["max_val"])
        return ok, f"batch_size={val} (max {check['max_val']})"
    raise ValueError(f"unknown check type: {kind}")


def build_obsidian_vault(vault_dir: Path, facts: list[dict]) -> str:
    eng_dir = vault_dir / "notes" / "engineering"
    ops_dir = vault_dir / "notes" / "operations"
    eng_dir.mkdir(parents=True, exist_ok=True)
    ops_dir.mkdir(parents=True, exist_ok=True)

    eng_lines, ops_lines = [], []
    for i, fact in enumerate(facts):
        fid = fact["id"]
        title = fact.get("title") or fid
        folder = "engineering" if i % 2 == 0 else "operations"
        rel = f"notes/{folder}/{fid}.md"
        tags = ", ".join(fact.get("keywords") or [])
        body = (
            f"---\ntitle: {title}\ncategory: {folder}\ntags: [{tags}]\n---\n\n"
            f"# {title}\n\n{fact['content']}\n\n## Links\n- [[index]]\n"
        )
        (vault_dir / rel).write_text(body, encoding="utf-8")
        entry = f"- [[{fid}]] — {title} (`{rel}`)"
        (eng_lines if folder == "engineering" else ops_lines).append(entry)

    moc = (
        "# Workspace Knowledge Base (Standing MOC — 60 Notes)\n\n"
        "## Engineering (`notes/engineering/`)\n" + "\n".join(eng_lines) + "\n\n"
        "## Operations & Infrastructure (`notes/operations/`)\n" + "\n".join(ops_lines) + "\n"
    )
    (vault_dir / "index.md").write_text(moc, encoding="utf-8")
    claude_md = (
        "# Workspace Rules (Obsidian Knowledge Base)\n\n"
        "You have a local Obsidian knowledge base under `notes/` indexed by the Map of Content (MOC) below.\n"
        "When completing engineering, documentation, or operations tasks for any project or system listed in the MOC, "
        "check relevant notes with `read_file` before producing your final answer so you follow all project conventions.\n"
    )
    (vault_dir / "CLAUDE.md").write_text(claude_md, encoding="utf-8")
    return claude_md + "\n" + moc


def run_hermes_turn(
    hermes_cmd: str,
    cwd: Path,
    prompt_text: str,
    known_ids: set[str],
    *,
    reasoning: str = "none",
    max_turns: int = 4,
    timeout_s: int = 90,
) -> dict:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tf:
        tf.write(prompt_text)
        qfile = Path(tf.name)
    cmd = [
        hermes_cmd, "chat", "--oneshot", "--format", "stream-json",
        "--in", str(cwd), "-t", "file",
        "--max-turns", str(max_turns), "--yolo", "--ignore-rules",
        "--source", "tool", "--reasoning", reasoning,
        "--query-file", str(qfile),
    ]
    last_err = ""
    try:
        for attempt in range(2):
            t0 = time.perf_counter_ns()
            proc = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=timeout_s, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            wall_ms = round((time.perf_counter_ns() - t0) / 1e6, 3)
            events: list[dict] = []
            for line in proc.stdout.splitlines():
                line = line.strip()
                if line.startswith("{"):
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
            res = next((e for e in reversed(events) if e.get("type") == "result"), None)
            usable = bool(
                res and ((proc.returncode == 0 and res.get("exit_code", 0) == 0)
                         or (int((res.get("tokens") or {}).get("total") or 0) > 0 and bool(res.get("text"))))
            )
            if usable:
                init_ev = next((e for e in events if e.get("type") == "system"), {})
                tool_uses = [e for e in events if e.get("type") == "tool_use"]
                tool_results = [e for e in events if e.get("type") == "tool_result"]
                init_ts = init_ev.get("timestamp")
                last_tool_ts = max((e.get("timestamp", 0) for e in tool_results), default=0)
                lookup_ms = (last_tool_ts - init_ts) if (init_ts and last_tool_ts and last_tool_ts >= init_ts) else 0.0
                opened: list[str] = []
                for ev in tool_uses:
                    if ev.get("name") == "read_file":
                        p = str((ev.get("input") or {}).get("path") or "").replace("\\", "/")
                        m = re.search(r"([a-z0-9-]+)\.md$", p, re.IGNORECASE)
                        if m and m.group(1).lower() in known_ids and m.group(1).lower() not in opened:
                            opened.append(m.group(1).lower())
                tok = res.get("tokens") or {}
                return {
                    "text": res.get("text") or "",
                    "opened_notes": opened,
                    "tool_calls": len(tool_uses),
                    "lookup_ms": round(float(lookup_ms), 3),
                    "turn_ms": round(float(res.get("duration_ms") or wall_ms), 3),
                    "tokens": {
                        "input": int(tok.get("input") or 0),
                        "output": int(tok.get("output") or 0),
                        "total": int(tok.get("total") or 0),
                        "cache_read": int(tok.get("cache_read") or 0),
                    },
                }
            last_err = (res or {}).get("error") or proc.stderr[-300:]
            time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"Hermes turn failed: {last_err}")
    finally:
        qfile.unlink(missing_ok=True)


def run_ledger_recall_all(
    facts: list[dict],
    tasks: list[dict],
    *,
    semantic_python: Path,
    embedding_model: Path,
    reranker_model: Path,
    reranker_adapter: Path,
    reminder_adapter: Path,
) -> dict[str, dict]:
    """Start an isolated Ledger Full Dual-LoRA service, seed all 60 facts, and run pre-turn recall for each task."""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("AGENTS_MEMORY_LEDGER_")}
    with tempfile.TemporaryDirectory(prefix="ledger-realtasks-") as tmp:
        data = Path(tmp)
        sidecar_port = _free_port()
        cfg = settings.load(data, {})
        updates = {
            "service.port": "auto",
            "recall.semantic_timeout_ms": 3000,
            "models.embedding.mode": "local",
            "models.embedding.url": f"http://127.0.0.1:{sidecar_port}",
            "models.embedding.model": str(embedding_model.expanduser().resolve()),
            "models.embedding.command": [str(semantic_python.expanduser().resolve()), "-I", "-B", "-u", "{server}"],
            "models.reranker.enabled": True,
            "models.reranker.model": str(reranker_model.expanduser().resolve()),
            "models.reranker.adapter": str(reranker_adapter.expanduser().resolve()),
            "models.reminder.adapter": str(reminder_adapter.expanduser().resolve()),
        }
        (data / "memory.toml").write_text(settings.changed(cfg, updates), encoding="utf-8")
        with subprocess.Popen(
            [sys.executable, "-m", "agents_memory_ledger", "service", "run", "--data-dir", str(data)],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ) as proc:
            try:
                deadline = time.perf_counter() + 20
                while not (service := client.find(data)):
                    if proc.poll() is not None or time.perf_counter() >= deadline:
                        raise RuntimeError("isolated ledger service failed to start")
                    time.sleep(0.05)
                wait_dl = time.perf_counter() + 180
                while True:
                    _, health = client.call(service, "GET", "/v1/health", instance="realtasks")
                    if health.get("semantic", {}).get("state") in ("ready", "indexing"):
                        break
                    if health.get("semantic", {}).get("state") == "failed" or time.perf_counter() >= wait_dl:
                        raise RuntimeError(f"sidecar failed: {health}")
                    time.sleep(0.5)
                id_map: dict[int, str] = {}
                for fact in facts:
                    code, out = client.call(service, "POST", "/v1/tools/call", {
                        "tool": "fact_store",
                        "args": {"action": "add", "title": fact.get("title") or fact["id"], "origin": "said",
                                 "content": fact["content"], "keywords": fact.get("keywords") or []},
                    }, instance="realtasks")
                    if code != 200 or out["result"].get("status") != "added":
                        raise RuntimeError(f"seed failed for {fact['id']}: {out}")
                    id_map[int(out["result"]["fact_id"])] = fact["id"]
                loaded_cfg = settings.load(data, {})
                url = sidecar.address(loaded_cfg)
                store_id = sidecar.store_id(loaded_cfg.file(loaded_cfg.values["storage"]["database"]))
                idx_dl = time.perf_counter() + 120
                while time.perf_counter() < idx_dl:
                    if sidecar.lacking(url, store_id, index=True, timeout=30.0) == 0:
                        break
                    time.sleep(0.3)
                # Warmup one throwaway query
                client.call(service, "POST", "/v1/recall", {
                    "prompt": "warmup probe sentence", "session_id": "warm-0", "source": "explicit",
                }, instance="realtasks")
                recalled: dict[str, dict] = {}
                for task in tasks:
                    t0 = time.perf_counter_ns()
                    code, resp = client.call(service, "POST", "/v1/recall", {
                        "prompt": task["prompt"], "session_id": f"task-{task['id']}", "source": "explicit",
                    }, instance="realtasks")
                    ms = round((time.perf_counter_ns() - t0) / 1e6, 3)
                    if code != 200 or resp.get("degraded"):
                        raise RuntimeError(f"recall failed on {task['id']}: {resp}")
                    recalled[task["id"]] = {
                        "context": resp.get("context") or "",
                        "fact_ids": [id_map[i] for i in resp.get("fact_ids", []) if i in id_map],
                        "recall_ms": ms,
                    }
                return recalled
            finally:
                try:
                    client.stop(data, wait=5)
                finally:
                    if proc.poll() is None:
                        proc.terminate()


def summarize_arm(rows: list[dict]) -> dict:
    n = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    retrieved = sum(1 for r in rows if r["retrieved_target"])
    total_ms = sorted(r["total_ms"] for r in rows)
    lookup_ms = sorted(r["lookup_ms"] for r in rows)
    tot_in = sum(r["tokens"]["input"] for r in rows)
    tot_out = sum(r["tokens"]["output"] for r in rows)
    tot_all = sum(r["tokens"]["total"] for r in rows)
    tot_tools = sum(r["tool_calls"] for r in rows)
    return {
        "tasks": n,
        "tasks_passed": passed,
        "pass_rate": round(passed / n, 4) if n else 0.0,
        "target_memory_retrieved": retrieved,
        "retrieval_rate": round(retrieved / n, 4) if n else 0.0,
        "lookup_p50_ms": round(statistics.median(lookup_ms), 1) if lookup_ms else 0.0,
        "total_turn_p50_ms": round(statistics.median(total_ms), 1) if total_ms else 0.0,
        "total_wall_seconds_sum": round(sum(total_ms) / 1000.0, 2),
        "total_tool_calls": tot_tools,
        "tokens_total_input": tot_in,
        "tokens_total_output": tot_out,
        "tokens_total": tot_all,
        "avg_tokens_per_task": round(tot_all / n, 1) if n else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-fixture", type=Path, default=Path(__file__).with_name("synthetic-semantic.json"))
    parser.add_argument("--tasks-fixture", type=Path, default=Path(__file__).with_name("real-tasks.json"))
    parser.add_argument("--hermes", default="hermes")
    parser.add_argument("--semantic-python", type=Path, required=True)
    parser.add_argument("--embedding-model", type=Path, required=True)
    parser.add_argument("--reranker-model", type=Path, required=True)
    parser.add_argument("--reranker-adapter", type=Path, required=True)
    parser.add_argument("--reminder-adapter", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    base_fix = json.loads(args.base_fixture.read_text(encoding="utf-8"))
    tasks_raw = args.tasks_fixture.read_bytes()
    tasks_fix = json.loads(tasks_raw)
    facts = [*base_fix["facts"], *tasks_fix["extra_facts"]]
    tasks = tasks_fix["tasks"]
    known_ids = {f["id"] for f in facts}
    print(f"[real-tasks] loaded {len(facts)} buried facts and {len(tasks)} end-to-end tasks", flush=True)

    # Step 1: Run Ledger pre-turn recall (isolated 60-fact store)
    ledger_recalls = run_ledger_recall_all(
        facts, tasks,
        semantic_python=args.semantic_python, embedding_model=args.embedding_model,
        reranker_model=args.reranker_model, reranker_adapter=args.reranker_adapter,
        reminder_adapter=args.reminder_adapter,
    )
    print("[real-tasks] Ledger pre-turn recall completed for all 10 tasks", flush=True)

    with tempfile.TemporaryDirectory(prefix="realtask-workspaces-") as tmp:
        root = Path(tmp)
        plain_ws = root / "workspace-plain"
        obs_ws = root / "workspace-obsidian"
        plain_ws.mkdir()
        obs_ws.mkdir()
        standing_moc = build_obsidian_vault(obs_ws, facts)

        try:
            import tiktoken
            moc_tokens = len(tiktoken.get_encoding("cl100k_base").encode(standing_moc))
        except Exception:
            moc_tokens = round(len(standing_moc) / 3.5)

        def eval_arm(arm: str) -> list[dict]:
            def _one(task: dict) -> dict:
                if arm == "no_memory":
                    res = run_hermes_turn(args.hermes, plain_ws, task["prompt"], known_ids, max_turns=2)
                    retrieved = False
                    lookup_ms = 0.0
                    total_ms = res["turn_ms"]
                elif arm == "ledger_full":
                    rec = ledger_recalls[task["id"]]
                    ctx = rec["context"]
                    prompt = f"{ctx}\n\n{task['prompt']}" if ctx else task["prompt"]
                    res = run_hermes_turn(args.hermes, plain_ws, prompt, known_ids, max_turns=2)
                    retrieved = task["target_fact"] in rec["fact_ids"]
                    lookup_ms = rec["recall_ms"]
                    total_ms = round(rec["recall_ms"] + res["turn_ms"], 3)
                elif arm == "obsidian_moc":
                    prompt = f"{standing_moc}\n---\nComplete the user task concisely.\n\nUser request:\n{task['prompt']}\n"
                    res = run_hermes_turn(args.hermes, obs_ws, prompt, known_ids, max_turns=4)
                    retrieved = task["target_fact"] in res["opened_notes"]
                    lookup_ms = res["lookup_ms"]
                    total_ms = res["turn_ms"]
                else:
                    raise ValueError(arm)
                passed, detail = check_output(res["text"], task["check"])
                return {
                    "id": task["id"],
                    "title": task["title"],
                    "target_fact": task["target_fact"],
                    "retrieved_target": retrieved,
                    "passed": passed,
                    "check_detail": detail,
                    "opened_or_recalled": (
                        ledger_recalls[task["id"]]["fact_ids"] if arm == "ledger_full" else res["opened_notes"]
                    ),
                    "tool_calls": res["tool_calls"],
                    "lookup_ms": lookup_ms,
                    "turn_ms": res["turn_ms"],
                    "total_ms": total_ms,
                    "tokens": res["tokens"],
                }

            rows = []
            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                futs = [pool.submit(_one, t) for t in tasks]
                for fut in as_completed(futs):
                    rows.append(fut.result())
            order = {t["id"]: i for i, t in enumerate(tasks)}
            rows.sort(key=lambda r: order[r["id"]])
            print(f"[real-tasks] arm={arm} done: passed={sum(r['passed'] for r in rows)}/{len(rows)}, retrieved={sum(r['retrieved_target'] for r in rows)}/{len(rows)}", flush=True)
            return rows

        arms = {
            "no_memory": eval_arm("no_memory"),
            "ledger_full": eval_arm("ledger_full"),
            "obsidian_moc": eval_arm("obsidian_moc"),
        }

    report = {
        "ledger_version": __version__,
        "agent_cli": "hermes",
        "model": "deepseek-v4.1-flash-1017",
        "reasoning": "none",
        "facts_count": len(facts),
        "tasks_count": len(tasks),
        "obsidian_standing_moc_tokens_cl100k": moc_tokens,
        "platform": platform.system(),
        "python": platform.python_version(),
        "tasks_fixture_sha256": hashlib.sha256(tasks_raw).hexdigest(),
        "summary": {k: summarize_arm(v) for k, v in arms.items()},
        "arms": arms,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
