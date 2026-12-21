"""Score all 11 dev-set rows (4 refs + L0 e3 + 6 L1/L2 candidates) on 3080 and freeze winner.

One model per process via `score-one`. Uses the exact BF16 instinct.judge path from 2026-12-21.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEVICE = "NVIDIA GeForce RTX 3080"
MIB = 2**20


def sha_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise SystemExit("STOP: " + msg)


def score_one(tag: str, adapter_arg: str, work_root: Path, base_2b_dir: str) -> None:
    import torch

    sem_dir = work_root / "src/agents_memory_ledger/engine/semantic"
    tr_dir = work_root / "training"
    for p in (sem_dir, tr_dir, work_root / "training/runs/group-20261220"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import instinct

    require(torch.cuda.is_available() and torch.cuda.get_device_name() == DEVICE, "wrong CUDA device")
    base_path = Path(base_2b_dir)
    for name, digest in instinct._FILES.items():
        require(sha_file(base_path / name) == digest, f"base hash mismatch: {name}")

    inputs = json.loads((work_root / "dev_inputs.json").read_bytes())
    new_groups = inputs["new_dev"]
    old_groups = inputs["old_dev"]

    adapter_path = None if adapter_arg == "NONE" else Path(adapter_arg)
    adapter_sha = sha_file(adapter_path) if adapter_path else None

    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"dev-{tag}-") as tmp:
        os.environ.update(
            SEMANTIC_DB=str(Path(tmp) / "unused.sqlite"),
            SEMANTIC_STORE_ID="offline",
            SEMANTIC_DEVICE="cuda",
            SEMANTIC_JUDGE_PROFILE="instinct-2b-bf16",
            SEMANTIC_LOG="",
            SEMANTIC_JUDGE_MODEL=str(base_path),
            SEMANTIC_JUDGE_ADAPTER=str(adapter_path) if adapter_path else "",
            SEMANTIC_KEEP_ADAPTER="",
            SEMANTIC_KEEP_MODEL="",
        )
        import managed_server as server

        window = instinct.BATCH["instinct-2b-bf16"]
        server.STATE["window"] = window
        if adapter_path:
            from unittest.mock import patch
            with patch.dict(instinct._ADAPTERS, {adapter_sha: 24}):
                server.STATE["judge"] = instinct.judge("instinct-2b-bf16", str(base_path), str(adapter_path))
        else:
            model, tok = instinct._load(str(base_path))
            server.STATE["judge"] = instinct._compact(model, tok, [2083, 9405])
        warm = server.judge_scores("warmup", ["warmup"] * 2, "strict")["strict"]
        require(len(warm) == 2 and all(math.isfinite(x) for x in warm), "warmup failed")
        require(not Path(server.DB).exists(), "unexpected store access")

    load_s = time.monotonic() - t0
    t_score = time.monotonic()

    new_scores: dict[str, list[float]] = {}
    for g in new_groups:
        q, docs = g["q"], g["docs"]
        vals: list[float] = []
        for pos in range(0, len(docs), window):
            chunk = docs[pos:pos + window]
            out = server.judge_scores(q, chunk, "strict")["strict"]
            require(len(out) == len(chunk) and all(math.isfinite(x) for x in out), f"bad new_dev score {g['key']}")
            vals.extend(float(x) for x in out)
        new_scores[g["key"]] = vals

    old_scores: list[dict] = []
    for g in old_groups:
        q, docs, keys, ys = g["q"], g["docs"], g["keys"], g["y"]
        vals = []
        for pos in range(0, len(docs), window):
            chunk = docs[pos:pos + window]
            out = server.judge_scores(q, chunk, "strict")["strict"]
            require(len(out) == len(chunk) and all(math.isfinite(x) for x in out), f"bad old_dev score {g['group_key']}")
            vals.extend(float(x) for x in out)
        for k, y, v in zip(keys, ys, vals, strict=True):
            old_scores.append({"id": k, "y": int(y), "value": float(v)})

    torch.cuda.synchronize()
    out_dir = work_root / "dev_scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{tag}.json"
    payload = {
        "tag": tag,
        "adapter_sha256": adapter_sha,
        "device": DEVICE,
        "window": window,
        "load_seconds": round(load_s, 2),
        "score_seconds": round(time.monotonic() - t_score, 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / MIB, 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / MIB, 2),
        "new_dev": new_scores,
        "old_dev": old_scores,
    }
    out_path.write_bytes(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
    print(f"[dev:{tag}] DONE score_s={payload['score_seconds']} sha={sha_file(out_path)}", flush=True)


def measure_new_dev(new_meta: list[dict], new_scores: dict[str, list[float]]) -> dict:
    rr = []
    hit1 = 0
    for g in new_meta:
        ys = g["y"]
        if sum(ys) == 0:
            continue
        vals = new_scores[g["key"]]
        require(len(vals) == len(ys), f"length mismatch on {g['key']}")
        # Full pool, score descending, tie-break by original pool order.
        order = sorted(range(len(ys)), key=lambda i: (-vals[i], i))
        rank = next(pos for pos, idx in enumerate(order, 1) if ys[idx] == 1)
        rr.append(1.0 / rank)
        if rank == 1:
            hit1 += 1
    require(len(rr) == 183, f"expected 183 positive dev groups, got {len(rr)}")
    return {"dev_groups": 183, "dev_hit1": hit1, "dev_mrr": math.fsum(rr) / len(rr)}


def measure_old_dev(old_scores: list[dict]) -> dict:
    sys.path.insert(0, str(ROOT / "training/runs/group-20261220"))
    import choose as gchoose

    res = gchoose.measure(old_scores)
    return {"old_hit1": res["hit1"], "old_mrr": res["mrr"], "old_loss": res["loss"]}


def select_and_freeze(scores_dir: Path, plan_path: Path, out_dir: Path) -> None:
    spec = json.loads(plan_path.read_bytes())
    raw_groups = [
        json.loads(line)
        for line in (HERE / "work/groups.jsonl").read_bytes().splitlines()
        if line.strip()
    ]
    new_meta = [
        {"key": g["key"], "y": [int(d["y"]) for d in g["docs"]], "base": [float(d["base"]) for d in g["docs"]]}
        for g in raw_groups
        if g["split"] == "dev"
    ]

    rows_out = []
    candidate_rows = []
    order = [
        ("base", "reference", None, None),
        ("e2", "reference", None, None),
        ("G1-e3", "reference", None, None),
        ("G2-e3", "reference", None, None),
        ("L0-e3", "diagnostic", "L0", 3),
        ("L1-e1", "candidate", "L1", 1),
        ("L1-e2", "candidate", "L1", 2),
        ("L1-e3", "candidate", "L1", 3),
        ("L2-e1", "candidate", "L2", 1),
        ("L2-e2", "candidate", "L2", 2),
        ("L2-e3", "candidate", "L2", 3),
    ]

    for tag, role, arm, epoch in order:
        p = scores_dir / f"{tag}.json"
        require(p.exists(), f"missing dev score file: {p}")
        data = json.loads(p.read_bytes())
        nd = measure_new_dev(new_meta, data["new_dev"])
        od = measure_old_dev(data["old_dev"])
        sel_score = nd["dev_mrr"] + od["old_mrr"] - 0.10 * od["old_loss"]
        row = {
            "tag": tag,
            "role": role,
            "arm": arm,
            "epoch": epoch,
            "adapter_sha256": data["adapter_sha256"],
            "scores_sha256": sha_file(p),
            **nd,
            **od,
            "selection_score": sel_score,
        }
        if tag == "base":
            # Sanity check: base dev_hit1 must match groups.jsonl base (154/183).
            require(nd["dev_hit1"] == 154, f"base dev_hit1 mismatch: {nd['dev_hit1']} != 154")
        rows_out.append(row)
        if role == "candidate":
            candidate_rows.append(row)

    require(len(candidate_rows) == 6, "expected 6 candidate epochs")
    # Tie-break: higher selection_score, higher dev_hit1, lower old_loss, earlier epoch, L1 before L2.
    winner = min(
        candidate_rows,
        key=lambda r: (-r["selection_score"], -r["dev_hit1"], r["old_loss"], r["epoch"], r["arm"]),
    )
    win_run = spec["candidates"][winner["arm"]]["run"]
    win_rel_path = f"training/runs/{win_run}/epoch-{winner['epoch']}/instinct.safetensors"
    require(sha_file(ROOT / win_rel_path) == winner["adapter_sha256"], "winner adapter hash mismatch")

    selected = {
        "plan_sha256": sha_file(plan_path),
        "rows": rows_out,
        "winner": {**winner, "run": win_run, "path": win_rel_path},
    }
    sel_path = out_dir / "selected.json"
    sel_path.write_bytes(json.dumps(selected, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n")

    l0_row = next(r for r in rows_out if r["tag"] == "L0-e3")
    l0_run = spec["diagnostic"]["L0"]["run"]
    l0_rel_path = f"training/runs/{l0_run}/epoch-3/instinct.safetensors"
    require(sha_file(ROOT / l0_rel_path) == l0_row["adapter_sha256"], "L0 adapter hash mismatch")

    frozen = {
        "plan_sha256": sha_file(plan_path),
        "selection_sha256": sha_file(sel_path),
        "winner": selected["winner"],
        "diagnostic_L0": {**l0_row, "run": l0_run, "path": l0_rel_path, "selectable": False},
        "scripts": {
            "eval_dev.py": sha_file(HERE / "eval_dev.py"),
            "fit_long.py": sha_file(HERE / "fit_long.py"),
            "plan_long.py": sha_file(HERE / "plan_long.py"),
        },
    }
    frozen_path = out_dir / "frozen.json"
    frozen_path.write_bytes(json.dumps(frozen, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n")
    print(f"[freeze] WINNER={winner['tag']} score={winner['selection_score']:.6f} frozen_sha={sha_file(frozen_path)}", flush=True)


def export_dev_inputs() -> None:
    sys.path.insert(0, str(ROOT / "training"))
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "training/runs/group-20261220"))
    sys.path.insert(0, str(HERE))
    import plan as gplan
    import recall_20261218 as old
    import score_old_base as sob
    import train as t

    raw_groups = [
        json.loads(line)
        for line in (HERE / "work/groups.jsonl").read_bytes().splitlines()
        if line.strip()
    ]
    new_dev = [
        {"key": g["key"], "q": g["q"], "docs": [d["text"] for d in g["docs"]]}
        for g in raw_groups
        if g["split"] == "dev"
    ]

    answers, rows, _, _, data = old.inputs("2b")
    dev_rows = [r for r in rows if r.dev]
    require(len(dev_rows) == 3339, f"expected 3339 old dev rows, got {len(dev_rows)}")
    old_dev = []
    for (source, gkey), idxs in gplan.groups(dev_rows).items():
        prompts = answers.tokenizer.batch_decode(
            [dev_rows[i].ids for i in idxs],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        qs, docs, keys, ys = [], [], [], []
        for idx, prompt in zip(idxs, prompts, strict=True):
            q, doc = sob.recover_query_doc(prompt, t.HEAD, t.READINGS["strict"], t.TAIL)
            require(t.judge_prompt(q, doc, "strict") == prompt, f"round-trip failed for {dev_rows[idx].key}")
            qs.append(q)
            docs.append(doc)
            keys.append(dev_rows[idx].key)
            ys.append(int(dev_rows[idx].target))
        require(len(set(qs)) == 1, f"query mismatch in old dev group {gkey}")
        old_dev.append({"source": source, "group_key": gkey, "q": qs[0], "keys": keys, "y": ys, "docs": docs})

    out_path = HERE / "work/dev_inputs.json"
    payload = {
        "encoded_old_dev_sha256": data["encoded_rows_sha256"]["dev"],
        "new_dev": new_dev,
        "old_dev": old_dev,
    }
    out_path.write_bytes(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
    print(f"[export-dev] wrote {out_path} ({out_path.stat().st_size} bytes, sha256={sha_file(out_path)})", flush=True)


def main() -> None:
    if len(sys.argv) == 2 and sys.argv[1] == "export":
        export_dev_inputs()
    elif len(sys.argv) == 6 and sys.argv[1] == "score-one":
        score_one(sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5])
    elif len(sys.argv) == 5 and sys.argv[1] == "freeze":
        select_and_freeze(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        raise SystemExit("usage: eval_dev.py export | score-one <tag> <adapter|NONE> <work_root> <base_2b_dir> | freeze <scores_dir> <plan> <out_dir>")


if __name__ == "__main__":
    main()
