"""Remote 3080 offline pool embedding (BGE-M3) and teacher scoring (Instinct 2B BF16 base).

One model per process. All inputs and model weights are SHA-256 verified before use.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
DEVICE = "NVIDIA GeForce RTX 3080"
MIB = 2**20


def sha_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise SystemExit("STOP: " + msg)


def verify_transfer(root: Path) -> int:
    manifest_path = root / "transfer.json"
    if not manifest_path.exists():
        return 0
    manifest = json.loads(manifest_path.read_bytes())
    for rel, expected in manifest.items():
        got = sha_file(root / rel)
        require(got == expected, f"transfer hash mismatch: {rel}")
    return len(manifest)


def run_embed(root: Path, bge_dir: str) -> None:
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    sys.path.insert(0, str(HERE))
    import pools as pools_mod

    require(torch.cuda.is_available() and torch.cuda.get_device_name() == DEVICE, "wrong CUDA device")
    n_checked = verify_transfer(root)
    print(f"[embed] verified {n_checked} transfer files, pid={os.getpid()}", flush=True)

    raw = json.loads((root / "raw_libraries.json").read_bytes())
    t0 = time.monotonic()
    model = SentenceTransformer(
        str(bge_dir), device="cuda", model_kwargs={"torch_dtype": torch.float16}, local_files_only=True
    )
    model.encode(["warmup"], normalize_embeddings=True, show_progress_bar=False)
    print(f"[embed] BGE-M3 loaded in {time.monotonic() - t0:.1f}s", flush=True)

    dense_top60: dict[str, list[list[int]]] = {}
    for lib in raw["libraries"]:
        docs = lib["docs"]
        if len(docs) <= 60:
            continue
        lib_id = lib["lib_id"]
        qs = [q["q"] for q in lib["queries"]]
        d_emb = model.encode(docs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        q_emb = model.encode(qs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        sims = np.asarray(q_emb, dtype=np.float32) @ np.asarray(d_emb, dtype=np.float32).T
        top_lists: list[list[int]] = []
        for row in sims:
            # Deterministic descending similarity, tie-break by smaller doc index.
            order = sorted(range(len(docs)), key=lambda i: (-float(row[i]), i))[:60]
            top_lists.append(order)
        dense_top60[lib_id] = top_lists
        print(f"[embed] {lib_id}: {len(qs)} queries x {len(docs)} docs -> top-60 done", flush=True)

    payload, stats = pools_mod.finalize_pools(raw, dense_top60)
    pools_path = root / "pools.json"
    stats_path = root / "pool_stats.json"
    pools_path.write_bytes(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
    stats["pools_sha256"] = sha_file(pools_path)
    stats["embed_seconds"] = round(time.monotonic() - t0, 2)
    stats_path.write_bytes(json.dumps(stats, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n")
    print(f"[embed] DONE pools_sha256={stats['pools_sha256']} elapsed={stats['embed_seconds']}s", flush=True)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


def _check_base_2b(base_dir: Path) -> None:
    import instinct

    require(not (base_dir / "model.safetensors").exists() and not (base_dir / "adapter_config.json").exists(),
            "ambiguous Instinct checkpoint")
    for name, digest in instinct._FILES.items():
        require(sha_file(base_dir / name) == digest, f"Instinct 2B base hash mismatch: {name}")


def run_teacher(root: Path, base_2b_dir: str) -> None:
    import torch

    require(torch.cuda.is_available() and torch.cuda.get_device_name() == DEVICE, "wrong CUDA device")
    n_checked = verify_transfer(root)
    print(f"[teacher] verified {n_checked} transfer files, pid={os.getpid()}", flush=True)

    sem_dir = root / "src/agents_memory_ledger/engine/semantic"
    sys.path.insert(0, str(sem_dir))
    import instinct

    base_path = Path(base_2b_dir)
    _check_base_2b(base_path)

    pools_path = root / "pools.json"
    pools_sha = sha_file(pools_path)
    pools_data = json.loads(pools_path.read_bytes())

    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="hs-teacher-") as work:
        os.environ.update(
            SEMANTIC_DB=str(Path(work) / "unused.sqlite"),
            SEMANTIC_STORE_ID="offline",
            SEMANTIC_DEVICE="cuda",
            SEMANTIC_JUDGE_PROFILE="instinct-2b-bf16",
            SEMANTIC_LOG="",
            SEMANTIC_JUDGE_MODEL=str(base_path),
            SEMANTIC_JUDGE_ADAPTER="",
            SEMANTIC_KEEP_ADAPTER="",
            SEMANTIC_KEEP_MODEL="",
        )
        import managed_server as server

        model, tok = instinct._load(str(base_path))
        window = instinct.BATCH["instinct-2b-bf16"]
        server.STATE["window"] = window
        server.STATE["judge"] = instinct._compact(model, tok, [2083, 9405])
        warm = server.judge_scores("warmup", ["warmup"] * 2, "strict")["strict"]
        require(len(warm) == 2 and all(math.isfinite(x) for x in warm), "warmup failed")
        require(not Path(server.DB).exists(), "unexpected store access")

    load_seconds = time.monotonic() - t0
    print(f"[teacher] Instinct 2B BF16 base loaded in {load_seconds:.1f}s (window={window})", flush=True)

    scored: dict[str, dict[str, list[float]]] = {"dev": {}, "train": {}}
    pair_counts = {"dev": 0, "train": 0}
    t_score = time.monotonic()
    total_pairs_all = sum(len(r["docs"]) for sp in ("dev", "train") for r in pools_data[sp])
    done_pairs = 0

    for split in ("dev", "train"):
        rows = pools_data[split]
        for idx, item in enumerate(rows, 1):
            qid = item["qid"]
            q = item["q"]
            docs = item["docs"]
            vals: list[float] = []
            for pos in range(0, len(docs), window):
                chunk = docs[pos:pos + window]
                out = server.judge_scores(q, chunk, "strict")["strict"]
                require(len(out) == len(chunk) and all(math.isfinite(x) for x in out),
                        f"nonfinite or wrong length on {qid}")
                vals.extend(out)
            require(len(vals) == len(docs), f"score count mismatch on {qid}")
            scored[split][qid] = vals
            pair_counts[split] += len(vals)
            done_pairs += len(vals)
            if idx % 200 == 0 or idx == len(rows):
                dt = time.monotonic() - t_score
                rate = done_pairs / max(dt, 1e-6)
                eta = (total_pairs_all - done_pairs) / max(rate, 1e-6)
                print(
                    f"[teacher] {split} {idx}/{len(rows)} pairs={done_pairs}/{total_pairs_all} "
                    f"rate={rate:.1f}/s elapsed={dt:.1f}s eta={eta:.0f}s",
                    flush=True,
                )

    torch.cuda.synchronize()
    total_seconds = time.monotonic() - t0
    result = {
        "pools_sha256": pools_sha,
        "base_sha256": instinct._FILES["model.safetensors-00001-of-00001.safetensors"],
        "device": DEVICE,
        "window": window,
        "pair_counts": pair_counts,
        "load_seconds": round(load_seconds, 2),
        "score_seconds": round(time.monotonic() - t_score, 2),
        "total_seconds": round(total_seconds, 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / MIB, 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / MIB, 2),
        "dev": scored["dev"],
        "train": scored["train"],
    }
    out_path = root / "teacher_scores.json"
    out_path.write_bytes(json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
    summary = {k: v for k, v in result.items() if k not in ("dev", "train")}
    summary["teacher_scores_sha256"] = sha_file(out_path)
    (root / "teacher_summary.json").write_bytes(json.dumps(summary, indent=2, sort_keys=True).encode("utf-8") + b"\n")
    print("[teacher] DONE", json.dumps(summary), flush=True)


def main() -> None:
    require(len(sys.argv) == 4 and sys.argv[1] in ("embed", "teacher"),
            "usage: remote_score.py <embed|teacher> <work_root> <model_dir>")
    op, root_arg, model_arg = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    if op == "embed":
        run_embed(root_arg, model_arg)
    else:
        run_teacher(root_arg, model_arg)


if __name__ == "__main__":
    main()
