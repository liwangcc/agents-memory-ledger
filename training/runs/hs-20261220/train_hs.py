"""Distill hs-rerank-1 (FP32) from Instinct 2B BF16 bare-base teacher scores (H1 / H2).

One model per process. Verifies pinned hs-rerank-1 hashes before loading and checks disk reload
consistency (<= 0.001 max abs diff on the first 100 dev pairs) after every epoch.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
DEVICE = "NVIDIA GeForce RTX 3080"
MIB = 2**20

HS_FILES = {
    "config.json": "e251098b9dd6498b2086bb1c21934a755cb41459001b80ffc19b9a6d9c030747",
    "model.safetensors": "4a3b0d9a505dd9fe810bfa411e23a45c33d6c6d5801e1b680f390edea7db2782",
    "tokenizer_config.json": "57a9e0f1129870478cb711c8a0b3734f04a1b8467d54ffe71563c2a1c7cd4589",
    "tokenizer.json": "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f",
}
HS_FORBIDDEN = ("adapter_config.json", "added_tokens.json", "special_tokens_map.json")

SHARED = {
    "base_model": "hindsight-ai/hs-rerank-1",
    "base_revision": "6bc7caf42bfcd5873ed76309cd0785cb1f550f51",
    "precision": "fp32",
    "trainable": "full_parameters",
    "optimizer": "AdamW",
    "lr": 2e-5,
    "weight_decay": 0.01,
    "betas": [0.9, 0.999],
    "eps": 1e-8,
    "schedule": "linear_warmup_cosine",
    "warmup_ratio": 0.05,
    "grad_clip": 1.0,
    "pools_per_step": 4,
    "max_length": 8192,
    "forward_chunk": 40,
    "temperature": 2.0,
    "seed": 0,
    "full_epochs": 3,
    "smoke_epochs": 1,
}

ARMS = {
    "H1": {"loss": "kl_softmax", "w_pair": 0.0},
    "H2": {"loss": "kl_softmax_plus_pair_diff_mse", "w_pair": 0.05},
}


def sha_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha_json(obj) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise SystemExit("STOP: " + msg)


def verify_hs_dir(hs_dir: Path) -> None:
    for name, expected in HS_FILES.items():
        require(sha_file(hs_dir / name) == expected, f"hs-rerank-1 hash mismatch: {name}")
    for bad in HS_FORBIDDEN:
        require(not (hs_dir / bad).exists(), f"ambiguous hs-rerank-1 file: {bad}")


def build_batch_plan(train_qids: list[str], epochs: int, pools_per_step: int, seed: int) -> list[list[list[str]]]:
    """Deterministic per-epoch pool shuffle grouped into optimizer steps of pools_per_step."""
    plan = []
    for ep in range(epochs):
        rng = random.Random(seed + ep)
        order = list(train_qids)
        rng.shuffle(order)
        steps = [order[i:i + pools_per_step] for i in range(0, len(order), pools_per_step)]
        plan.append(steps)
    return plan


def batch_plan_summary(plan: list[list[list[str]]]) -> list[dict]:
    return [
        {"epoch": ep, "steps": len(steps), "pools": sum(len(s) for s in steps), "sha256": sha_json(steps)}
        for ep, steps in enumerate(plan, 1)
    ]


def pool_loss(student_logits, teacher_scores, temperature: float, w_pair: float):
    import torch
    import torch.nn.functional as F

    t = torch.tensor(teacher_scores, dtype=torch.float32, device=student_logits.device)
    s = student_logits.float()
    log_p_s = F.log_softmax(s / temperature, dim=0)
    p_t = F.softmax(t / temperature, dim=0)
    kl = F.kl_div(log_p_s, p_t, reduction="sum") * (temperature ** 2)
    if w_pair <= 0.0:
        return kl, kl.detach().item(), 0.0
    diff_s = s[:, None] - s[None, :]
    diff_t = t[:, None] - t[None, :]
    pair_mse = F.mse_loss(diff_s, diff_t, reduction="mean")
    total = kl + w_pair * pair_mse
    return total, kl.detach().item(), pair_mse.detach().item()


def _forward_pool(model, tokenizer, query: str, docs: list[str], device: str, max_length: int, chunk: int):
    import torch
    from torch.utils.checkpoint import checkpoint

    if len(docs) <= chunk:
        enc = tokenizer([query] * len(docs), docs, padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        return model(**enc).logits[:, 0]

    parts = []
    for i in range(0, len(docs), chunk):
        sub = docs[i:i + chunk]
        enc = tokenizer([query] * len(sub), sub, padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt")
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)

        def _fn(a, b):
            return model(input_ids=a, attention_mask=b).logits[:, 0]

        parts.append(checkpoint(_fn, ids, mask, use_reentrant=False))
    return torch.cat(parts, dim=0)


def score_pairs_eval(model, tokenizer, items: list[dict], device: str, max_length: int = 8192) -> dict[str, list[float]]:
    import torch

    model.eval()
    out: dict[str, list[float]] = {}
    with torch.inference_mode():
        for item in items:
            q = item["q"]
            docs = item["docs"]
            scores: list[float] = []
            for i in range(0, len(docs), 16):
                batch = docs[i:i + 16]
                enc = tokenizer([q] * len(batch), batch, padding=True, truncation=True,
                                max_length=max_length, return_tensors="pt")
                logits = model(**enc.to(device)).logits[:, 0].tolist()
                require(len(logits) == len(batch) and all(math.isfinite(x) for x in logits),
                        f"nonfinite eval score on {item['qid']}")
                scores.extend(logits)
            out[item["qid"]] = scores
    return out


def eval_dev_metrics(dev_items: list[dict], teacher_dev: dict[str, list[float]], hs_dev: dict[str, list[float]]) -> dict:
    """Compute Section 4 dev metrics: overall (zh+en) and per language (zh, en; ru informational)."""
    def _rank(vals: list[float]) -> list[int]:
        return sorted(range(len(vals)), key=lambda i: (-vals[i], i))

    def _agg(subset: list[dict]) -> dict:
        if not subset:
            return {"queries": 0}
        gt20_ratios = []
        all_ratios = []
        top1_in_t3 = 0
        orig_pos_q = 0
        orig_top1_hit = 0
        for item in subset:
            qid = item["qid"]
            hs_r = _rank(hs_dev[qid])
            t_r = _rank(teacher_dev[qid])
            k5 = min(5, len(hs_r))
            k20 = min(20, len(hs_r))
            k3 = min(3, len(hs_r))
            keep_ratio = len(set(hs_r[:k20]) & set(t_r[:k5])) / k5
            all_ratios.append(keep_ratio)
            if len(hs_r) > 20:
                gt20_ratios.append(keep_ratio)
            if hs_r[0] in set(t_r[:k3]):
                top1_in_t3 += 1
            if item["has_orig_pos"]:
                orig_pos_q += 1
                if item["labels"][hs_r[0]] == 1:
                    orig_top1_hit += 1
        t20_gt20 = sum(gt20_ratios) / len(gt20_ratios) if gt20_ratios else 0.0
        t1_t3 = top1_in_t3 / len(subset)
        return {
            "queries": len(subset),
            "queries_pool_gt20": len(gt20_ratios),
            "top20_keep_teacher_top5_gt20": round(t20_gt20, 6),
            "top20_keep_teacher_top5_all": round(sum(all_ratios) / len(all_ratios), 6),
            "hs_top1_in_teacher_top3": round(t1_t3, 6),
            "orig_label_pos_queries": orig_pos_q,
            "orig_label_top1_hit": round(orig_top1_hit / orig_pos_q, 6) if orig_pos_q else 0.0,
            "composite": round(0.6 * t20_gt20 + 0.4 * t1_t3, 6),
        }

    zh_en = [x for x in dev_items if x["lang"] in ("zh", "en")]
    res = {
        "zh_en": _agg(zh_en),
        "zh": _agg([x for x in dev_items if x["lang"] == "zh"]),
        "en": _agg([x for x in dev_items if x["lang"] == "en"]),
    }
    ru = [x for x in dev_items if x["lang"] == "ru"]
    if ru:
        res["ru_info"] = _agg(ru)
    return res


def first_100_pairs(dev_items: list[dict], hs_dev: dict[str, list[float]]) -> list[dict]:
    pairs = []
    for item in dev_items:
        qid = item["qid"]
        for idx, (doc, score) in enumerate(zip(item["docs"], hs_dev[qid], strict=True)):
            pairs.append({"qid": qid, "idx": idx, "q": item["q"], "doc": doc, "score": score})
            if len(pairs) == 100:
                return pairs
    require(len(pairs) == 100, "fewer than 100 dev pairs")
    return pairs


def verify_reload(ckpt_dir: Path, ref_pairs: list[dict], device: str, max_length: int = 8192) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    opts = dict(local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(ckpt_dir, **opts)
    reloaded = AutoModelForSequenceClassification.from_pretrained(
        ckpt_dir, dtype=torch.float32, use_safetensors=True, **opts
    ).to(device).eval()
    actual = []
    with torch.inference_mode():
        for i in range(0, len(ref_pairs), 16):
            batch = ref_pairs[i:i + 16]
            enc = tok([p["q"] for p in batch], [p["doc"] for p in batch],
                      padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            actual.extend(reloaded(**enc.to(device)).logits[:, 0].tolist())
    del reloaded
    torch.cuda.empty_cache()
    diffs = [abs(a - p["score"]) for a, p in zip(actual, ref_pairs, strict=True)]
    max_diff = max(diffs)
    require(all(math.isfinite(d) for d in diffs) and max_diff <= 0.001,
            f"reload consistency failed: max_abs_diff={max_diff}")
    return {"n": len(diffs), "passed": True, "max_abs_diff": max_diff}


def train_arm(arm: str, root: Path, hs_dir: Path, epochs: int, out_dir: Path, plan_sha: str | None) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

    require(arm in ARMS, f"unknown arm {arm}")
    require(torch.cuda.is_available() and torch.cuda.get_device_name() == DEVICE, "wrong CUDA device")
    require(not out_dir.exists(), f"output dir already exists: {out_dir}")
    verify_hs_dir(hs_dir)

    pools_path = root / "pools.json"
    teacher_path = root / "teacher_scores.json"
    pools_data = json.loads(pools_path.read_bytes())
    teacher_data = json.loads(teacher_path.read_bytes())
    require(teacher_data["pools_sha256"] == sha_file(pools_path), "teacher_scores / pools mismatch")

    train_items = pools_data["train"]
    dev_items = pools_data["dev"]
    train_by_id = {x["qid"]: x for x in train_items}
    train_teacher = teacher_data["train"]
    dev_teacher = teacher_data["dev"]

    batch_plan = build_batch_plan([x["qid"] for x in train_items], epochs, SHARED["pools_per_step"], SHARED["seed"])
    schedule_summary = batch_plan_summary(batch_plan)

    out_dir.mkdir(parents=True, exist_ok=False)
    log_path = out_dir / "train.log"
    with log_path.open("x", encoding="utf-8") as log_f, redirect_stdout(log_f), redirect_stderr(log_f):
        t0 = time.monotonic()
        meta = {
            "arm": arm,
            "pid": os.getpid(),
            "device": DEVICE,
            "epochs": epochs,
            "plan_sha256": plan_sha,
            "pools_sha256": sha_file(pools_path),
            "teacher_scores_sha256": sha_file(teacher_path),
            "shared": SHARED,
            "arm_recipe": ARMS[arm],
            "schedule": schedule_summary,
            "status": "running",
            "epochs_log": [],
        }
        try:
            torch.manual_seed(SHARED["seed"])
            torch.cuda.manual_seed_all(SHARED["seed"])
            torch.cuda.reset_peak_memory_stats()
            free_before = torch.cuda.mem_get_info()[0] / MIB

            opts = dict(local_files_only=True, trust_remote_code=False)
            tokenizer = AutoTokenizer.from_pretrained(hs_dir, **opts)
            model = AutoModelForSequenceClassification.from_pretrained(
                hs_dir, dtype=torch.float32, use_safetensors=True, **opts
            ).to("cuda")
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            meta["trainable_params"] = n_params
            meta["free_before_mib"] = round(free_before, 2)
            print(f"[{arm}] loaded hs-rerank-1 FP32 params={n_params} free_mib={free_before:.1f}", flush=True)

            # Evaluate epoch 0 (untrained original hs-rerank-1) on internal dev pool.
            base_dev_scores = score_pairs_eval(model, tokenizer, dev_items, "cuda", SHARED["max_length"])
            base_metrics = eval_dev_metrics(dev_items, dev_teacher, base_dev_scores)
            meta["epoch0_dev"] = base_metrics
            print(f"[{arm}] epoch 0 (base) dev={json.dumps(base_metrics)}", flush=True)

            total_steps = sum(len(s) for s in batch_plan)
            warmup_steps = max(1, int(total_steps * SHARED["warmup_ratio"]))
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=SHARED["lr"],
                weight_decay=SHARED["weight_decay"],
                betas=tuple(SHARED["betas"]),
                eps=SHARED["eps"],
            )
            scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
            w_pair = ARMS[arm]["w_pair"]
            temp = SHARED["temperature"]

            global_step = 0
            for ep_idx, steps in enumerate(batch_plan, 1):
                ep_t0 = time.monotonic()
                model.train()
                loss_curve = []
                ep_loss_sum = 0.0
                ep_kl_sum = 0.0
                ep_pair_sum = 0.0
                ep_pools = 0

                for step_i, qids in enumerate(steps, 1):
                    optimizer.zero_grad(set_to_none=True)
                    step_loss = 0.0
                    step_kl = 0.0
                    step_pair = 0.0
                    n_p = len(qids)
                    for qid in qids:
                        item = train_by_id[qid]
                        logits = _forward_pool(
                            model, tokenizer, item["q"], item["docs"], "cuda",
                            SHARED["max_length"], SHARED["forward_chunk"]
                        )
                        loss, kl_v, pair_v = pool_loss(logits, train_teacher[qid], temp, w_pair)
                        val = loss.item()
                        require(math.isfinite(val), f"nonfinite loss ep={ep_idx} step={step_i} qid={qid}")
                        (loss / n_p).backward()
                        del logits, loss
                        step_loss += val / n_p
                        step_kl += kl_v / n_p
                        step_pair += pair_v / n_p

                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), SHARED["grad_clip"]).item()
                    require(math.isfinite(grad_norm) and grad_norm > 0.0,
                            f"abnormal grad_norm={grad_norm} ep={ep_idx} step={step_i}")
                    optimizer.step()
                    scheduler.step()
                    global_step += 1

                    ep_loss_sum += step_loss * n_p
                    ep_kl_sum += step_kl * n_p
                    ep_pair_sum += step_pair * n_p
                    ep_pools += n_p

                    if step_i == 1 or step_i % 100 == 0 or step_i == len(steps):
                        rec_pt = {
                            "step": step_i,
                            "global_step": global_step,
                            "loss": round(step_loss, 6),
                            "kl": round(step_kl, 6),
                            "pair_mse": round(step_pair, 6),
                            "grad_norm": round(grad_norm, 6),
                            "lr": round(scheduler.get_last_lr()[0], 8),
                            "elapsed_s": round(time.monotonic() - ep_t0, 1),
                        }
                        loss_curve.append(rec_pt)
                        print(f"[{arm}] ep {ep_idx} step {step_i}/{len(steps)} {json.dumps(rec_pt)}", flush=True)

                torch.cuda.synchronize()
                ep_train_s = time.monotonic() - ep_t0

                # Eval on internal dev pool + save + reload check.
                dev_scores = score_pairs_eval(model, tokenizer, dev_items, "cuda", SHARED["max_length"])
                dev_metrics = eval_dev_metrics(dev_items, dev_teacher, dev_scores)
                ref100 = first_100_pairs(dev_items, dev_scores)

                ckpt_dir = out_dir / f"epoch-{ep_idx}"
                ckpt_dir.mkdir(parents=True, exist_ok=False)
                model.save_pretrained(ckpt_dir, safe_serialization=True)
                tokenizer.save_pretrained(ckpt_dir)
                weights_sha = sha_file(ckpt_dir / "model.safetensors")

                reload_check = verify_reload(ckpt_dir, ref100, "cuda", SHARED["max_length"])
                ep_rec = {
                    "epoch": ep_idx,
                    "steps": len(steps),
                    "pools": ep_pools,
                    "train_seconds": round(ep_train_s, 2),
                    "mean_loss": round(ep_loss_sum / ep_pools, 6),
                    "mean_kl": round(ep_kl_sum / ep_pools, 6),
                    "mean_pair_mse": round(ep_pair_sum / ep_pools, 6),
                    "loss_curve": loss_curve,
                    "dev": dev_metrics,
                    "weights_sha256": weights_sha,
                    "reload_check": reload_check,
                }
                meta["epochs_log"].append(ep_rec)
                print(f"[{arm}] ep {ep_idx} DONE dev={json.dumps(dev_metrics)} reload={json.dumps(reload_check)}",
                      flush=True)

            meta["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / MIB, 2)
            meta["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / MIB, 2)
            meta["total_seconds"] = round(time.monotonic() - t0, 2)
            meta["status"] = "completed"
        except BaseException:
            meta["status"] = "failed"
            meta["total_seconds"] = round(time.monotonic() - t0, 2)
            traceback.print_exc()
            raise
        finally:
            (out_dir / "manifest.json").write_bytes(
                json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n"
            )
    print(f"[{arm}] FINISHED status={meta['status']} total={meta['total_seconds']}s "
          f"peak_alloc={meta.get('peak_allocated_mib')}MiB peak_res={meta.get('peak_reserved_mib')}MiB", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=sorted(ARMS))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--hs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--plan-sha", type=str, default=None)
    args = p.parse_args()
    train_arm(args.arm, args.root, args.hs, args.epochs, args.out, args.plan_sha)


if __name__ == "__main__":
    main()
