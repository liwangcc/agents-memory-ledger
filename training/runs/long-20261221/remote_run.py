"""Remote 3080 pool embedding (BGE-M3) and reranker scoring (base, e2, hs).

One model per process. All transferred inputs and model checkpoints are SHA-256 verified.
Reuses helpers from training/runs/hs-20261220/remote_score.py.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent


def _load_rs(root: Path):
    hs_dir = root / "training" / "runs" / "hs-20261220"
    if str(hs_dir) not in sys.path:
        sys.path.insert(0, str(hs_dir))
    import remote_score as rs
    return rs


def _detect_2b_impl() -> dict:
    """Inspect whether causal_conv1d and flash-linear-attention kernels are active in this environment."""
    info: dict[str, object] = {}
    for mod_name in ("causal_conv1d", "fla"):
        try:
            mod = __import__(mod_name)
            info[mod_name] = getattr(mod, "__version__", "present")
        except Exception:
            info[mod_name] = None
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as m
        info["transformers_causal_conv1d_fn"] = m.causal_conv1d_fn is not None
        info["transformers_chunk_gated_delta_rule"] = m.chunk_gated_delta_rule is not None
    except Exception as exc:
        info["transformers_kernel_probe_error"] = type(exc).__name__
    info["using_fast_kernels"] = bool(info.get("causal_conv1d") and info.get("fla"))
    return info


def run_embed(root: Path, bge_dir: str) -> None:
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    rs = _load_rs(root)
    rs.require(torch.cuda.is_available() and torch.cuda.get_device_name() == rs.DEVICE, "wrong CUDA device")
    n_checked = rs.verify_transfer(root)
    print(f"[embed] verified {n_checked} transfer files, pid={os.getpid()}", flush=True)

    raw = json.loads((root / "raw_stores.json").read_bytes())
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    model = SentenceTransformer(
        str(bge_dir), device="cuda", model_kwargs={"torch_dtype": torch.float16}, local_files_only=True
    )
    model.encode(["warmup"], normalize_embeddings=True, show_progress_bar=False)
    load_s = time.monotonic() - t0
    print(f"[embed] BGE-M3 loaded in {load_s:.1f}s", flush=True)

    pools_out: dict[str, list[str]] = {}
    pool_inputs: dict[str, dict] = {}
    t_run = time.monotonic()

    for store in raw["stores"]:
        sid = store["store_id"]
        turn_ids = store["turn_ids"]
        docs = store["docs"]
        qs = [q["q"] for q in store["questions"]]

        d_emb = model.encode(docs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        q_emb = model.encode(qs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        sims = np.asarray(q_emb, dtype=np.float32) @ np.asarray(d_emb, dtype=np.float32).T

        for qrec, row in zip(store["questions"], sims, strict=True):
            dense_top60 = sorted(range(len(docs)), key=lambda i: (-float(row[i]), i))[:60]
            cand_idx = list(dict.fromkeys([*dense_top60, *qrec["lexical_top20"][:20]]))
            key = qrec["key"]
            pools_out[key] = [turn_ids[i] for i in cand_idx]
            pool_inputs[key] = {"q": qrec["q"], "docs": [docs[i] for i in cand_idx]}
        print(f"[embed] {sid}: {len(qs)} queries x {len(docs)} turns done", flush=True)

    torch.cuda.synchronize()
    pools_path = root / "pools.json"
    inputs_path = root / "pool_inputs.json"
    pools_path.write_bytes(json.dumps(pools_out, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
    inputs_path.write_bytes(json.dumps(pool_inputs, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")

    stats = {
        "model": "bge-m3",
        "device": rs.DEVICE,
        "questions": len(pools_out),
        "total_pairs": sum(len(v) for v in pools_out.values()),
        "load_seconds": round(load_s, 2),
        "embed_seconds": round(time.monotonic() - t_run, 2),
        "total_seconds": round(time.monotonic() - t0, 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / rs.MIB, 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / rs.MIB, 2),
        "pools_sha256": rs.sha_file(pools_path),
    }
    (root / "stats_embed.json").write_bytes(json.dumps(stats, indent=2, sort_keys=True).encode("utf-8") + b"\n")
    print("[embed] DONE", json.dumps(stats), flush=True)


def run_instinct(root: Path, base_2b_dir: str, with_e2: bool) -> None:
    import torch

    rs = _load_rs(root)
    tag = "e2" if with_e2 else "base"
    rs.require(torch.cuda.is_available() and torch.cuda.get_device_name() == rs.DEVICE, "wrong CUDA device")
    n_checked = rs.verify_transfer(root)
    print(f"[{tag}] verified {n_checked} transfer files, pid={os.getpid()}", flush=True)

    sem_dir = root / "src" / "agents_memory_ledger" / "engine" / "semantic"
    sys.path.insert(0, str(sem_dir))
    import instinct

    base_path = Path(base_2b_dir)
    adapter_path = root / "models" / "instinct-2b" / "adapter-24l-e2.safetensors"
    if not with_e2:
        rs._check_base_2b(base_path)

    pool_inputs = json.loads((root / "pool_inputs.json").read_bytes())
    keys = list(pool_inputs.keys())
    total_pairs = sum(len(pool_inputs[k]["docs"]) for k in keys)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"long-{tag}-") as work:
        os.environ.update(
            SEMANTIC_DB=str(Path(work) / "unused.sqlite"),
            SEMANTIC_STORE_ID="offline",
            SEMANTIC_DEVICE="cuda",
            SEMANTIC_JUDGE_PROFILE="instinct-2b-bf16",
            SEMANTIC_LOG="",
            SEMANTIC_JUDGE_MODEL=str(base_path),
            SEMANTIC_JUDGE_ADAPTER=str(adapter_path) if with_e2 else "",
            SEMANTIC_KEEP_ADAPTER="",
            SEMANTIC_KEEP_MODEL="",
        )
        import managed_server as server

        window = instinct.BATCH["instinct-2b-bf16"]
        server.STATE["window"] = window
        if with_e2:
            server.STATE["judge"] = instinct.judge("instinct-2b-bf16", str(base_path), str(adapter_path))
        else:
            model, tok = instinct._load(str(base_path))
            server.STATE["judge"] = instinct._compact(model, tok, [2083, 9405])
        warm = server.judge_scores("warmup", ["warmup"] * 2, "strict")["strict"]
        rs.require(len(warm) == 2 and all(math.isfinite(x) for x in warm), "warmup failed")
        rs.require(not Path(server.DB).exists(), "unexpected store access")

    load_s = time.monotonic() - t0
    impl = _detect_2b_impl()
    print(f"[{tag}] loaded in {load_s:.1f}s (window={window}, fast_kernels={impl['using_fast_kernels']})", flush=True)

    scores: dict[str, list[float]] = {}
    t_score = time.monotonic()
    done_pairs = 0
    for idx, k in enumerate(keys, 1):
        item = pool_inputs[k]
        q = item["q"]
        docs = item["docs"]
        vals: list[float] = []
        for pos in range(0, len(docs), window):
            chunk = docs[pos:pos + window]
            out = server.judge_scores(q, chunk, "strict")["strict"]
            rs.require(len(out) == len(chunk) and all(math.isfinite(x) for x in out), f"bad scores on {k}")
            vals.extend(out)
        rs.require(len(vals) == len(docs), f"count mismatch on {k}")
        scores[k] = vals
        done_pairs += len(vals)
        if idx % 100 == 0 or idx == len(keys):
            dt = time.monotonic() - t_score
            rate = done_pairs / max(dt, 1e-6)
            eta = (total_pairs - done_pairs) / max(rate, 1e-6)
            print(f"[{tag}] {idx}/{len(keys)} pairs={done_pairs}/{total_pairs} rate={rate:.1f}/s elapsed={dt:.1f}s eta={eta:.0f}s",
                  flush=True)

    torch.cuda.synchronize()
    out_path = root / f"scores_{tag}.json"
    out_path.write_bytes(json.dumps(scores, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
    stats = {
        "model": tag,
        "device": rs.DEVICE,
        "window": window,
        "questions": len(scores),
        "total_pairs": done_pairs,
        "load_seconds": round(load_s, 2),
        "score_seconds": round(time.monotonic() - t_score, 2),
        "total_seconds": round(time.monotonic() - t0, 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / rs.MIB, 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / rs.MIB, 2),
        "implementation": impl,
        "scores_sha256": rs.sha_file(out_path),
    }
    (root / f"stats_{tag}.json").write_bytes(json.dumps(stats, indent=2, sort_keys=True).encode("utf-8") + b"\n")
    print(f"[{tag}] DONE", json.dumps(stats), flush=True)


def run_hs(root: Path, hs_dir: str) -> None:
    import torch

    rs = _load_rs(root)
    rs.require(torch.cuda.is_available() and torch.cuda.get_device_name() == rs.DEVICE, "wrong CUDA device")
    n_checked = rs.verify_transfer(root)
    print(f"[hs] verified {n_checked} transfer files, pid={os.getpid()}", flush=True)

    sem_dir = root / "src" / "agents_memory_ledger" / "engine" / "semantic"
    sys.path.insert(0, str(sem_dir))
    import wide_judge

    pool_inputs = json.loads((root / "pool_inputs.json").read_bytes())
    keys = list(pool_inputs.keys())
    total_pairs = sum(len(pool_inputs[k]["docs"]) for k in keys)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    hs = wide_judge.CrossEncoder(hs_dir, "cuda")
    warm = hs("warmup", ["warmup"])
    rs.require(len(warm) == 1 and math.isfinite(warm[0]), "hs warmup failed")
    load_s = time.monotonic() - t0
    print(f"[hs] hs-rerank-1 FP32 loaded in {load_s:.1f}s", flush=True)

    scores: dict[str, list[float]] = {}
    t_score = time.monotonic()
    done_pairs = 0
    for idx, k in enumerate(keys, 1):
        item = pool_inputs[k]
        vals = hs(item["q"], item["docs"])
        rs.require(len(vals) == len(item["docs"]) and all(math.isfinite(x) for x in vals), f"bad hs scores on {k}")
        scores[k] = vals
        done_pairs += len(vals)
        if idx % 200 == 0 or idx == len(keys):
            dt = time.monotonic() - t_score
            rate = done_pairs / max(dt, 1e-6)
            eta = (total_pairs - done_pairs) / max(rate, 1e-6)
            print(f"[hs] {idx}/{len(keys)} pairs={done_pairs}/{total_pairs} rate={rate:.1f}/s elapsed={dt:.1f}s eta={eta:.0f}s",
                  flush=True)

    torch.cuda.synchronize()
    out_path = root / "scores_hs.json"
    out_path.write_bytes(json.dumps(scores, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
    stats = {
        "model": "hs",
        "device": rs.DEVICE,
        "questions": len(scores),
        "total_pairs": done_pairs,
        "load_seconds": round(load_s, 2),
        "score_seconds": round(time.monotonic() - t_score, 2),
        "total_seconds": round(time.monotonic() - t0, 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / rs.MIB, 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / rs.MIB, 2),
        "scores_sha256": rs.sha_file(out_path),
    }
    (root / "stats_hs.json").write_bytes(json.dumps(stats, indent=2, sort_keys=True).encode("utf-8") + b"\n")
    print("[hs] DONE", json.dumps(stats), flush=True)


def main() -> None:
    if len(sys.argv) != 4 or sys.argv[1] not in ("embed", "base", "e2", "hs"):
        raise SystemExit("usage: remote_run.py <embed|base|e2|hs> <work_root> <model_dir>")
    op, root_arg, model_arg = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    if op == "embed":
        run_embed(root_arg, model_arg)
    elif op == "base":
        run_instinct(root_arg, model_arg, with_e2=False)
    elif op == "e2":
        run_instinct(root_arg, model_arg, with_e2=True)
    else:
        run_hs(root_arg, model_arg)


if __name__ == "__main__":
    main()
