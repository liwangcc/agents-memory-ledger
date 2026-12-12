"""External baseline runner: upstream Holographic v0.30.1 (no keywords & same keywords) on a synthetic fixture."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import statistics
import tempfile
import time
from pathlib import Path

from agents_memory_ledger.engine.holographic import HolographicMemoryProvider


def run_holographic(fixture: dict, *, with_keywords: bool, repeats: int = 1) -> dict:
    with tempfile.TemporaryDirectory(prefix="holo-bench-") as tmp:
        root = Path(tmp)
        provider = HolographicMemoryProvider()
        provider._config = {
            "db_path": str(root / "memory_store.db"),
            "min_trust_threshold": 0.3,
            "prefetch_repeat_turns": 6,
            "recall_indicator": False,
        }
        provider.initialize("bench-seed", hermes_home=str(root), agent_context="primary")
        id_map: dict[int, str] = {}
        try:
            for fact in fixture["facts"]:
                args = {"action": "add", "origin": "said", "content": fact["content"]}
                if with_keywords and fact.get("keywords"):
                    args["keywords"] = fact["keywords"]
                raw = provider.handle_tool_call("fact_store", args)
                parsed = json.loads(raw)
                fid = parsed.get("fact_id")
                if fid is None:
                    raise RuntimeError(f"failed to seed {fact['id']}: {parsed}")
                id_map[int(fid)] = fact["id"]

            def query_once(q: dict, sid: str) -> tuple[list[str], float]:
                t0 = time.perf_counter_ns()
                ctx = provider.prefetch(q["text"], session_id=sid)
                ms = round((time.perf_counter_ns() - t0) / 1e6, 3)
                # Upstream Holographic renders facts as "- #N [trust] ..." lines
                found_ids = [int(m) for m in re.findall(r"(?m)^-\s+#(\d+)\b", ctx or "")]
                shown = [id_map[i] for i in found_ids if i in id_map][:5]
                return shown, ms

            # Warmup
            for q in fixture["queries"]:
                query_once(q, f"warm-{q['id']}")

            rows = []
            for rep in range(repeats):
                for q in fixture["queries"]:
                    shown, ms = query_once(q, f"rep{rep}-{q['id']}")
                    rows.append({"qid": q["id"], "shown": shown, "ms": ms})
        finally:
            provider.shutdown()

    return rows


def summarize(rows: list[dict], fixture: dict, repeats: int) -> dict:
    targets = {q["id"]: set(q["targets"]) for q in fixture["queries"]}
    first = rows[: len(targets)]
    positives = [r for r in first if targets[r["qid"]]]
    negatives = [r for r in first if not targets[r["qid"]]]
    times = sorted(r["ms"] for r in rows)
    target_hits_shown = sum(len(targets[r["qid"]].intersection(r["shown"])) for r in first)
    non_target_shown = sum(len(set(r["shown"]) - targets[r["qid"]]) for r in first)
    total_shown = target_hits_shown + non_target_shown
    snr_ratio = round(target_hits_shown / non_target_shown, 3) if non_target_shown else None
    precision = round(target_hits_shown / total_shown, 4) if total_shown else 1.0
    hits_at_5 = sum(bool(targets[r["qid"]].intersection(r["shown"])) for r in positives)
    return {
        "hits_at_5": hits_at_5,
        "positive_queries": len(positives),
        "recall_rate": round(hits_at_5 / len(positives), 4) if positives else 0.0,
        "negative_queries": len(negatives),
        "negative_queries_with_output": sum(bool(r["shown"]) for r in negatives),
        "target_facts_shown": target_hits_shown,
        "non_target_facts_at_5": non_target_shown,
        "precision": precision,
        "snr_signal_to_noise": snr_ratio,
        "query_count": len(times),
        "warm_p50_ms": round(statistics.median(times), 3),
        "warm_p95_ms": times[math.ceil(len(times) * 0.95) - 1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=Path(__file__).with_name("synthetic-semantic.json"))
    parser.add_argument("--no-keywords", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    raw = args.fixture.read_bytes()
    fixture = json.loads(raw)
    rows = run_holographic(fixture, with_keywords=not args.no_keywords, repeats=args.repeats)
    out = {
        "engine": "holographic 0.30.1 (upstream commit 76689f95)",
        "with_keywords": not args.no_keywords,
        "platform": platform.system(),
        "python": platform.python_version(),
        "fixture": args.fixture.name,
        "fixture_sha256": hashlib.sha256(raw).hexdigest(),
        "repeats": args.repeats,
        "summary": summarize(rows, fixture, args.repeats),
        "rows": rows,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
