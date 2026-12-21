"""Export old 2026-12-18 mixed training groups and score them on 3080 with BF16 base.

Uses the exact same BF16 base scoring implementation as remote_run.py (2026-12-21).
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
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = HERE / "work"
DEVICE = "NVIDIA GeForce RTX 3080"
MIB = 2**20


def sha_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise SystemExit("STOP: " + msg)


def recover_query_doc(prompt: str, head: str, reading: str, tail: str) -> tuple[str, str]:
    prefix = f"{head}<Instruct>: {reading}\n<Query>: "
    require(prompt.startswith(prefix) and prompt.endswith(tail), "prompt boundary mismatch")
    body = prompt[len(prefix):-len(tail)]
    q, sep, doc = body.partition("\n<Document>: ")
    require(sep == "\n<Document>: ", "missing document separator")
    return q, doc


def export_bundle() -> None:
    sys.path.insert(0, str(ROOT / "training"))
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "training/runs/group-20261220"))
    import plan as gplan
    import recall_20261218 as old
    import train as t

    WORK.mkdir(parents=True, exist_ok=True)
    answers, rows, _, _, data = old.inputs("2b")
    train_rows = [r for r in rows if not r.dev]
    require(len(train_rows) == 30434, f"expected 30434 old train rows, got {len(train_rows)}")

    old_groups = gplan.groups(train_rows)
    mixed_groups = []
    total_pairs = 0
    for (source, gkey), idxs in old_groups.items():
        ys = {train_rows[i].target for i in idxs}
        if len(ys) != 2:
            continue
        prompts = answers.tokenizer.batch_decode(
            [train_rows[i].ids for i in idxs],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        pairs_q = []
        docs = []
        keys = []
        targets = []
        for idx, prompt in zip(idxs, prompts, strict=True):
            q, doc = recover_query_doc(prompt, t.HEAD, t.READINGS["strict"], t.TAIL)
            require(t.judge_prompt(q, doc, "strict") == prompt, f"round-trip failed for {train_rows[idx].key}")
            pairs_q.append(q)
            docs.append(doc)
            keys.append(train_rows[idx].key)
            targets.append(int(train_rows[idx].target))
        require(len(set(pairs_q)) == 1, f"query mismatch inside group {gkey}")
        mixed_groups.append({
            "source": source,
            "group_key": gkey,
            "q": pairs_q[0],
            "keys": keys,
            "y": targets,
            "docs": docs,
        })
        total_pairs += len(docs)

    payload = {
        "encoded_train_sha256": data["encoded_rows_sha256"]["train"],
        "mixed_queries": len(mixed_groups),
        "total_pairs": total_pairs,
        "groups": mixed_groups,
    }
    in_path = WORK / "old_mixed_inputs.json"
    in_path.write_bytes(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
    print(f"[export] wrote {in_path} ({len(mixed_groups)} mixed queries, {total_pairs} pairs)", flush=True)

    sem_dir = ROOT / "src/agents_memory_ledger/engine/semantic"
    hs_dir = ROOT / "training/runs/hs-20261220"
    bundle_files = [
        ("old_mixed_inputs.json", in_path),
        ("training/runs/long-20261221/score_old_base.py", HERE / "score_old_base.py"),
        ("training/runs/hs-20261220/remote_score.py", hs_dir / "remote_score.py"),
    ]
    for name in ("managed_server.py", "instinct.py", "wide_judge.py", "reranker_prompt.py"):
        bundle_files.append((f"src/agents_memory_ledger/engine/semantic/{name}", sem_dir / name))

    manifest = {rel: sha_file(path) for rel, path in bundle_files}
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    zip_path = WORK / "old_base_transfer.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as zf:
        for rel, path in bundle_files:
            zf.write(path, rel)
        zf.writestr("transfer.json", manifest_bytes)
    print(f"[export] wrote {zip_path} ({zip_path.stat().st_size} bytes, sha256={sha_file(zip_path)})", flush=True)


def score_remote(work_root: Path, base_2b_dir: str) -> None:
    import torch

    hs_dir = work_root / "training/runs/hs-20261220"
    sys.path.insert(0, str(hs_dir))
    import remote_score as rs

    require(torch.cuda.is_available() and torch.cuda.get_device_name() == DEVICE, "wrong CUDA device")
    n_checked = rs.verify_transfer(work_root)
    print(f"[old-base] verified {n_checked} transfer files, pid={os.getpid()}", flush=True)

    sem_dir = work_root / "src/agents_memory_ledger/engine/semantic"
    sys.path.insert(0, str(sem_dir))
    import instinct

    base_path = Path(base_2b_dir)
    rs._check_base_2b(base_path)

    data = json.loads((work_root / "old_mixed_inputs.json").read_bytes())
    groups = data["groups"]
    total_pairs = data["total_pairs"]

    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="old-base-") as tmp:
        os.environ.update(
            SEMANTIC_DB=str(Path(tmp) / "unused.sqlite"),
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

        window = instinct.BATCH["instinct-2b-bf16"]
        server.STATE["window"] = window
        model, tok = instinct._load(str(base_path))
        server.STATE["judge"] = instinct._compact(model, tok, [2083, 9405])
        warm = server.judge_scores("warmup", ["warmup"] * 2, "strict")["strict"]
        require(len(warm) == 2 and all(math.isfinite(x) for x in warm), "warmup failed")
        require(not Path(server.DB).exists(), "unexpected store access")

    load_s = time.monotonic() - t0
    print(f"[old-base] loaded in {load_s:.1f}s (window={window})", flush=True)

    scores_by_key: dict[str, float] = {}
    t_score = time.monotonic()
    done_pairs = 0
    for idx, g in enumerate(groups, 1):
        q = g["q"]
        docs = g["docs"]
        keys = g["keys"]
        vals: list[float] = []
        for pos in range(0, len(docs), window):
            chunk = docs[pos:pos + window]
            out = server.judge_scores(q, chunk, "strict")["strict"]
            require(len(out) == len(chunk) and all(math.isfinite(x) for x in out), f"bad scores on {g['group_key']}")
            vals.extend(out)
        require(len(vals) == len(keys), f"count mismatch on {g['group_key']}")
        for k, v in zip(keys, vals, strict=True):
            require(k not in scores_by_key, f"duplicate key {k}")
            scores_by_key[k] = float(v)
        done_pairs += len(vals)
        if idx % 200 == 0 or idx == len(groups):
            dt = time.monotonic() - t_score
            rate = done_pairs / max(dt, 1e-6)
            eta = (total_pairs - done_pairs) / max(rate, 1e-6)
            print(f"[old-base] {idx}/{len(groups)} pairs={done_pairs}/{total_pairs} rate={rate:.1f}/s elapsed={dt:.1f}s eta={eta:.0f}s", flush=True)

    torch.cuda.synchronize()
    require(len(scores_by_key) == total_pairs, "pair count mismatch")
    out_obj = {
        "encoded_train_sha256": data["encoded_train_sha256"],
        "base_sha256": instinct._FILES["model.safetensors-00001-of-00001.safetensors"],
        "device": DEVICE,
        "window": window,
        "mixed_queries": len(groups),
        "total_pairs": total_pairs,
        "scores": scores_by_key,
    }
    out_path = work_root / "old_base_scores.json"
    out_path.write_bytes(json.dumps(out_obj, ensure_ascii=False, allow_nan=False, sort_keys=True).encode("utf-8") + b"\n")
    stats = {
        "device": DEVICE,
        "window": window,
        "mixed_queries": len(groups),
        "total_pairs": total_pairs,
        "load_seconds": round(load_s, 2),
        "score_seconds": round(time.monotonic() - t_score, 2),
        "total_seconds": round(time.monotonic() - t0, 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / MIB, 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / MIB, 2),
        "old_base_scores_sha256": sha_file(out_path),
    }
    (work_root / "old_base_stats.json").write_bytes(json.dumps(stats, indent=2, sort_keys=True).encode("utf-8") + b"\n")
    print("[old-base] DONE", json.dumps(stats), flush=True)


def main() -> None:
    if len(sys.argv) == 2 and sys.argv[1] == "export":
        export_bundle()
    elif len(sys.argv) == 4 and sys.argv[1] == "score":
        score_remote(Path(sys.argv[2]), sys.argv[3])
    else:
        raise SystemExit("usage: score_old_base.py export | score <work_root> <base_2b_dir>")


if __name__ == "__main__":
    main()
