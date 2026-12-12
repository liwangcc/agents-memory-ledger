"""External baseline runner: Obsidian Markdown Vault (2 folders + standing MOC graph) driven by Hermes CLI.

Models the popular X (Karpathy LLM Wiki), YouTube (MOC + CLAUDE.md), and Douyin/Bilibili
("two Markdown folders + standing index/graph") workflow on the exact same synthetic fixture,
recording Recall, Precision/SNR, tool-call latency, and exact LLM token usage.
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
import statistics
import subprocess
import tempfile
import time


ENGINEERING_IDS = {
    "kestrel-db", "harbor-commits", "oriole-icons", "linden-pnpm", "cobalt-retry",
    "alder-theme", "trellis-drop", "quartz-batch", "willow-csv", "amber-pdf",
    "banyan-branch", "sparrow-mobile", "cobalt-currency", "fern-lint", "prism-charts",
    "pebble-docs",
}


def build_vault(vault_dir: Path, fixture: dict) -> tuple[str, dict[str, str]]:
    """Create a realistic Obsidian vault with two folders (engineering/, operations/), wikilinks, and index.md."""
    eng_dir = vault_dir / "notes" / "engineering"
    ops_dir = vault_dir / "notes" / "operations"
    eng_dir.mkdir(parents=True, exist_ok=True)
    ops_dir.mkdir(parents=True, exist_ok=True)

    path_map: dict[str, str] = {}
    eng_lines: list[str] = []
    ops_lines: list[str] = []

    for fact in fixture["facts"]:
        fid = fact["id"]
        title = fact.get("title") or fid
        folder = "engineering" if fid in ENGINEERING_IDS else "operations"
        rel = f"notes/{folder}/{fid}.md"
        path_map[fid] = rel
        tags = ", ".join(fact.get("keywords") or [])
        note_body = (
            "---\n"
            f"title: {title}\n"
            f"category: {folder}\n"
            f"tags: [{tags}]\n"
            "---\n\n"
            f"# {title}\n\n"
            f"{fact['content']}\n\n"
            "## Links\n"
            "- [[index]]\n"
        )
        (vault_dir / rel).write_text(note_body, encoding="utf-8")
        entry = f"- [[{fid}]] — {title} (`{rel}`)"
        (eng_lines if folder == "engineering" else ops_lines).append(entry)

    moc = (
        "# Knowledge Base Index (Standing MOC)\n\n"
        "## Engineering (`notes/engineering/`)\n"
        + "\n".join(eng_lines)
        + "\n\n## Operations & Infrastructure (`notes/operations/`)\n"
        + "\n".join(ops_lines)
        + "\n"
    )
    (vault_dir / "index.md").write_text(moc, encoding="utf-8")

    claude_md = (
        "# Obsidian AI Memory Rules\n\n"
        "This workspace is an Obsidian Markdown knowledge base.\n"
        "- `index.md` is the standing Map of Content (MOC) for notes in `notes/engineering/` and `notes/operations/`.\n"
        "- Before answering a question about a specific project rule, team convention, or stored preference listed in the MOC, "
        "read the matching note file(s) with `read_file` (or `search_files`).\n"
        "- For general computer-science questions, generic coding help, or casual chat unrelated to these project notes, "
        "answer directly without opening any files.\n"
    )
    (vault_dir / "CLAUDE.md").write_text(claude_md, encoding="utf-8")
    return claude_md + "\n" + moc, path_map


def _extract_note_ids(events: list[dict], known_ids: set[str]) -> list[str]:
    """Extract ordered unique note IDs read or searched from tool_use / tool_result events."""
    found: list[str] = []
    seen: set[str] = set()

    def record(slug: str) -> None:
        if slug in known_ids and slug not in seen:
            seen.add(slug)
            found.append(slug)

    for ev in events:
        if ev.get("type") == "tool_use":
            name = ev.get("name", "")
            inp = ev.get("input") or {}
            if name == "read_file":
                p = str(inp.get("path") or "")
                m = re.search(r"([a-z0-9-]+)\.md$", p.replace("\\", "/"), re.IGNORECASE)
                if m:
                    record(m.group(1).lower())
        elif ev.get("type") == "tool_result":
            # If search_files returned matching content snippets from note files, count those notes too
            if ev.get("name") == "search_files":
                out = str(ev.get("output") or "")
                for m in re.finditer(r"notes[/\\]+(?:engineering|operations)[/\\]+([a-z0-9-]+)\.md", out, re.IGNORECASE):
                    record(m.group(1).lower())
    return found


def run_one(
    hermes_cmd: str,
    vault_dir: Path,
    standing_prompt: str,
    query: dict,
    known_ids: set[str],
    *,
    model: str | None = None,
    provider: str | None = None,
    reasoning: str = "none",
    max_turns: int = 4,
    timeout_s: int = 90,
) -> dict:
    full_prompt = (
        f"{standing_prompt}\n"
        "---\n"
        "Follow the Obsidian AI Memory Rules above. Answer concisely.\n\n"
        f"User message: {query['text']}\n"
    )
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tf:
        tf.write(full_prompt)
        qfile = Path(tf.name)

    cmd = [
        hermes_cmd, "chat", "--oneshot", "--format", "stream-json",
        "--in", str(vault_dir), "-t", "file",
        "--max-turns", str(max_turns), "--yolo", "--ignore-rules",
        "--source", "tool", "--reasoning", reasoning,
        "--query-file", str(qfile),
    ]
    if provider:
        cmd.extend(["--provider", provider])
    if model:
        cmd.extend(["--model", model])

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
            result_ev = next((e for e in reversed(events) if e.get("type") == "result"), None)
            has_usable_result = bool(
                result_ev
                and (
                    (proc.returncode == 0 and result_ev.get("exit_code", 0) == 0)
                    or (int((result_ev.get("tokens") or {}).get("total") or 0) > 0 and bool(result_ev.get("text")))
                )
            )
            if has_usable_result:
                init_ev = next((e for e in events if e.get("type") == "system"), {})
                tool_uses = [e for e in events if e.get("type") == "tool_use"]
                tool_results = [e for e in events if e.get("type") == "tool_result"]
                init_ts = init_ev.get("timestamp")
                last_tool_ts = max((e.get("timestamp", 0) for e in tool_results), default=0)
                lookup_ms = (last_tool_ts - init_ts) if (init_ts and last_tool_ts and last_tool_ts >= init_ts) else 0
                shown = _extract_note_ids(events, known_ids)
                tokens = result_ev.get("tokens") or {}
                return {
                    "qid": query["id"],
                    "shown": shown,
                    "tool_calls": len(tool_uses),
                    "lookup_ms": round(float(lookup_ms), 3),
                    "turn_ms": round(float(result_ev.get("duration_ms") or wall_ms), 3),
                    "wall_ms": wall_ms,
                    "tokens": {
                        "input": int(tokens.get("input") or 0),
                        "output": int(tokens.get("output") or 0),
                        "total": int(tokens.get("total") or 0),
                        "cache_read": int(tokens.get("cache_read") or 0),
                    },
                    "model": init_ev.get("model") or model or "",
                    "exit_code": int(result_ev.get("exit_code", proc.returncode)),
                    "error": "",
                }
            last_err = (result_ev or {}).get("error") or (result_ev or {}).get("text") or proc.stderr[-300:]
            time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"query {query['id']} failed after retries: {last_err}")
    finally:
        qfile.unlink(missing_ok=True)


def summarize(rows: list[dict], fixture: dict) -> dict:
    targets = {q["id"]: set(q["targets"]) for q in fixture["queries"]}
    by_id = {r["qid"]: r for r in rows}
    ordered = [by_id[q["id"]] for q in fixture["queries"] if q["id"] in by_id]
    positives = [r for r in ordered if targets[r["qid"]]]
    negatives = [r for r in ordered if not targets[r["qid"]]]

    hits_at_5 = sum(bool(targets[r["qid"]].intersection(r["shown"][:5])) for r in positives)
    target_shown = sum(len(targets[r["qid"]].intersection(r["shown"][:5])) for r in ordered)
    non_target_shown = sum(len(set(r["shown"][:5]) - targets[r["qid"]]) for r in ordered)
    total_shown = target_shown + non_target_shown
    neg_fp = sum(bool(r["shown"]) for r in negatives)

    turn_times = sorted(r["turn_ms"] for r in ordered)
    lookup_times = sorted(r["lookup_ms"] for r in ordered if r["tool_calls"] > 0)
    all_lookup_times = sorted(r["lookup_ms"] for r in ordered)
    total_in = sum(r["tokens"]["input"] for r in ordered)
    total_out = sum(r["tokens"]["output"] for r in ordered)
    total_tok = sum(r["tokens"]["total"] for r in ordered)
    total_cache = sum(r["tokens"]["cache_read"] for r in ordered)
    total_tools = sum(r["tool_calls"] for r in ordered)

    def p95(vals: list[float]) -> float:
        return round(vals[math.ceil(len(vals) * 0.95) - 1], 3) if vals else 0.0

    return {
        "hits_at_5": hits_at_5,
        "positive_queries": len(positives),
        "recall_rate": round(hits_at_5 / len(positives), 4) if positives else 0.0,
        "negative_queries": len(negatives),
        "negative_queries_with_output": neg_fp,
        "target_facts_shown": target_shown,
        "non_target_facts_at_5": non_target_shown,
        "precision": round(target_shown / total_shown, 4) if total_shown else 1.0,
        "snr_signal_to_noise": round(target_shown / non_target_shown, 3) if non_target_shown else None,
        "query_count": len(ordered),
        "total_tool_calls": total_tools,
        "avg_tool_calls_per_query": round(total_tools / len(ordered), 3) if ordered else 0.0,
        "lookup_p50_ms_when_called": round(statistics.median(lookup_times), 3) if lookup_times else 0.0,
        "lookup_p95_ms_when_called": p95(lookup_times),
        "lookup_p50_ms_all": round(statistics.median(all_lookup_times), 3) if all_lookup_times else 0.0,
        "turn_p50_ms": round(statistics.median(turn_times), 3) if turn_times else 0.0,
        "turn_p95_ms": p95(turn_times),
        "tokens_total_input": total_in,
        "tokens_total_output": total_out,
        "tokens_total": total_tok,
        "tokens_total_cache_read": total_cache,
        "avg_tokens_per_query": round(total_tok / len(ordered), 1) if ordered else 0.0,
        "avg_input_tokens_per_query": round(total_in / len(ordered), 1) if ordered else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=Path(__file__).with_name("synthetic-semantic.json"))
    parser.add_argument("--hermes", default="hermes", help="Path to hermes CLI executable")
    parser.add_argument("--model", default="", help="Optional Hermes model override")
    parser.add_argument("--provider", default="", help="Optional Hermes provider override")
    parser.add_argument("--reasoning", default="none")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of queries (for smoke testing)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    raw = args.fixture.read_bytes()
    fixture = json.loads(raw)
    queries = fixture["queries"][: args.limit] if args.limit > 0 else fixture["queries"]
    known_ids = {f["id"] for f in fixture["facts"]}

    checkpoint = args.out.with_suffix(".checkpoint.jsonl")
    cached: dict[str, dict] = {}
    if checkpoint.is_file():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[rec["qid"]] = rec

    with tempfile.TemporaryDirectory(prefix="obsidian-vault-") as tmp:
        vault = Path(tmp)
        standing_prompt, _ = build_vault(vault, fixture)
        standing_chars = len(standing_prompt)
        rows: list[dict] = [cached[q["id"]] for q in queries if q["id"] in cached]
        todo = [q for q in queries if q["id"] not in cached]
        done = len(rows)
        if done:
            print(f"[obsidian] resumed {done}/{len(queries)} from checkpoint", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {
                pool.submit(
                    run_one, args.hermes, vault, standing_prompt, q, known_ids,
                    model=args.model or None, provider=args.provider or None, reasoning=args.reasoning,
                ): q["id"]
                for q in todo
            }
            for fut in as_completed(futs):
                row = fut.result()
                rows.append(row)
                with checkpoint.open("a", encoding="utf-8") as cf:
                    cf.write(json.dumps(row, ensure_ascii=False) + "\n")
                done += 1
                if done % 10 == 0 or done == len(queries):
                    print(f"[obsidian] {done}/{len(queries)} completed", flush=True)
        baseline_row = run_one(
            args.hermes, vault, "", {"id": "baseline", "text": "What is 2 + 2? Answer with one number."}, set(),
            model=args.model or None, provider=args.provider or None, reasoning=args.reasoning, max_turns=1,
        )
    checkpoint.unlink(missing_ok=True)

    order = {q["id"]: idx for idx, q in enumerate(queries)}
    rows.sort(key=lambda r: order[r["qid"]])
    sub_fixture = {**fixture, "queries": queries}
    detected_model = next((r["model"] for r in rows if r.get("model")), args.model or "deepseek-v4.1-flash-1017")
    # Measure exact standing MOC token count (cl100k_base) and a 1-turn no-MOC Hermes baseline for fair overhead math
    try:
        import tiktoken
        moc_tokens = len(tiktoken.get_encoding("cl100k_base").encode(standing_prompt))
    except Exception:
        moc_tokens = round(standing_chars / 3.5)
    base_in = baseline_row["tokens"]["input"]
    summary = summarize(rows, sub_fixture)
    net_extra_in = sum(max(0, r["tokens"]["input"] - base_in) for r in rows)
    summary.update({
        "standing_moc_tokens_cl100k": moc_tokens,
        "hermes_no_memory_baseline_input_tokens": base_in,
        "net_obsidian_extra_input_tokens_total": net_extra_in,
        "avg_net_obsidian_extra_input_tokens_per_query": round(net_extra_in / len(rows), 1) if rows else 0.0,
    })
    report = {
        "method": "Obsidian Markdown Vault (2 folders + standing MOC index.md + agent read_file via Hermes CLI)",
        "agent_cli": "hermes",
        "model": detected_model,
        "reasoning": args.reasoning,
        "standing_moc_chars": standing_chars,
        "standing_moc_tokens_cl100k": moc_tokens,
        "platform": platform.system(),
        "python": platform.python_version(),
        "fixture": args.fixture.name,
        "fixture_sha256": hashlib.sha256(raw).hexdigest(),
        "summary": summary,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
