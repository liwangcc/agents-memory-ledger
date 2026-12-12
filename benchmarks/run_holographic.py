"""External baseline runner: upstream Holographic v0.30.1 (no keywords & same keywords) on a synthetic fixture."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import math
import platform
import re
import statistics
import tempfile
import threading
import time
from pathlib import Path

from agents_memory_ledger.engine.holographic import HolographicMemoryProvider


def _start_bge_server(model_dir: Path):
    """Minimal local OpenAI-compatible /v1/embeddings shim backed by the same local BGE-M3 model."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(str(model_dir.expanduser().resolve()), device=device)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            if not self.path.rstrip("/").endswith("/embeddings"):
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            inp = body.get("input", [])
            texts = [inp] if isinstance(inp, str) else list(inp)
            vecs = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
            payload = json.dumps({
                "object": "list",
                "data": [{"object": "embedding", "index": i, "embedding": vec.tolist()} for i, vec in enumerate(vecs)],
                "model": body.get("model", "bge-m3"),
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port, device


def run_holographic(fixture: dict, *, with_keywords: bool, repeats: int = 1,
                    embedding_model: Path | None = None) -> tuple[list[dict], dict]:
    server = None
    meta: dict = {"embeddings": "off"}
    if embedding_model is not None:
        server, port, device = _start_bge_server(embedding_model)
        meta = {"embeddings": "on", "embedding_model": "bge-m3", "device": device, "outlier_gate": "z_bar(N, margin=1.0)"}

    try:
        with tempfile.TemporaryDirectory(prefix="holo-bench-") as tmp:
            root = Path(tmp)
            cfg: dict = {
                "db_path": str(root / "memory_store.db"),
                "min_trust_threshold": 0.3,
                "prefetch_repeat_turns": 6,
                "recall_indicator": False,
            }
            if server is not None:
                cfg.update({
                    "embeddings": "on",
                    "embedding_url": f"http://127.0.0.1:{port}/v1",
                    "embedding_model": "bge-m3",
                    "embedding_timeout": 3.0,
                })
            provider = HolographicMemoryProvider(cfg)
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

                if server is not None:
                    # Index all seeded facts via Holographic's own catch-up worker
                    for _ in range(10):
                        provider._catch_up_vectors()
                        tag = provider._embedding.tag
                        if not provider._retriever.vector_index(tag).pending(100, allowed=lambda _t: True):
                            break
                    embedded_count = provider._store._conn.execute("SELECT COUNT(*) FROM fact_embeddings").fetchone()[0]
                    if embedded_count != len(fixture["facts"]):
                        raise RuntimeError(f"expected {len(fixture['facts'])} embedded facts, got {embedded_count}")
                    meta["facts_embedded"] = int(embedded_count)

                def query_once(q: dict, sid: str) -> tuple[list[str], float]:
                    t0 = time.perf_counter_ns()
                    ctx = provider.prefetch(q["text"], session_id=sid)
                    ms = round((time.perf_counter_ns() - t0) / 1e6, 3)
                    found_ids = [int(m) for m in re.findall(r"(?m)^-\s+#(\d+)\b", ctx or "")]
                    shown = [id_map[i] for i in found_ids if i in id_map][:5]
                    return shown, ms

                # Warmup with a throwaway string so measured queries are not cached
                provider.prefetch("warmup latency probe sentence", session_id="warm-0")

                rows = []
                for rep in range(repeats):
                    for q in fixture["queries"]:
                        shown, ms = query_once(q, f"rep{rep}-{q['id']}")
                        rows.append({"qid": q["id"], "shown": shown, "ms": ms})
            finally:
                provider.shutdown()
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()

    return rows, meta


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
    parser.add_argument("--embedding-model", type=Path, help="Enable upstream Holographic embeddings + z-score outlier gate with local BGE-M3")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    raw = args.fixture.read_bytes()
    fixture = json.loads(raw)
    rows, meta = run_holographic(fixture, with_keywords=not args.no_keywords, repeats=args.repeats,
                                 embedding_model=args.embedding_model)
    out = {
        "engine": "holographic 0.30.1 (upstream commit 76689f95)",
        "with_keywords": not args.no_keywords,
        **meta,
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
