"""Train L0 (diagnostic), L1, and L2 on 3080. No resume. One fresh 2B base per process.

Reuses functions from training/runs/group-20261220/fit_group.py and fit_20261218.py.
"""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
import gc
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
DEVICE = "NVIDIA GeForce RTX 3080"


@dataclass
class Row:
    ids: list[int]
    target: int
    task: str
    kind: str
    key: str
    dev: bool


def _setup_paths(work_root: Path):
    for p in (
        work_root / "training/runs/long-20261221",
        work_root / "training/runs/group-20261220",
        work_root / "training",
        work_root / "src",
        work_root / "src/agents_memory_ledger/engine/semantic",
    ):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


def verify_transfer(work_root: Path, file_sha, require) -> dict:
    manifest_path = work_root / "transfer.json"
    require(manifest_path.exists(), "missing transfer.json")
    manifest = json.loads(manifest_path.read_bytes())
    for rel, expected in manifest.items():
        require(file_sha(work_root / rel) == expected, f"transfer hash mismatch: {rel}")
    return manifest


def objective_long(logits, answers, labels, groups, recipe, base_vals=None):
    """Reuse fit_group.objective for CE + listwise, and add L2 base-preserving KL term."""
    import fit_group
    import plan_long
    import torch

    loss = fit_group.objective(logits, answers, labels, groups, recipe)
    w_kl = recipe.get("w_kl", 0)
    if w_kl:
        fit_group.require(base_vals is not None, "L2 requires base_vals")
        scores = logits[:, answers.ids[1]].float() - logits[:, answers.ids[0]].float()
        offset = 0
        kls = []
        for group in groups:
            end = offset + len(group)
            ys = labels[offset:end]
            b_list = base_vals[offset:end]
            if plan_long.chunk_base_top_is_pos(ys, b_list):
                chunk = scores[offset:end]
                b = torch.tensor(b_list, dtype=torch.float32, device=logits.device)
                kl = torch.nn.functional.kl_div(
                    chunk.log_softmax(0), b.log_softmax(0), reduction="sum", log_target=True
                )
                kls.append(kl)
            offset = end
        fit_group.require(offset == len(labels), "kl chunk offsets")
        if kls:
            loss = loss + w_kl * torch.stack(kls).mean()
    return loss


def env_info(t, torch, run_mod) -> dict:
    packages = ("triton", "tokenizers", "accelerate", "numpy", "safetensors")
    vers = dict(t.versions())
    for p in packages:
        try:
            vers[p] = version(p)
        except Exception:
            vers[p] = None
    return dict(
        gpu=torch.cuda.get_device_name(),
        python=platform.python_version(),
        versions=vers,
        torch_build=str(torch.__version__),
        cuda=torch.version.cuda,
        kernels=t.kernel_info(),
        total_mib=torch.cuda.get_device_properties(0).total_memory / run_mod.MIB,
    )


def run_arm(arm: str, work_root: Path, base_2b_dir: Path, expected_plan_sha: str) -> None:
    _setup_paths(work_root)
    import fit_20261218 as fit
    import fit_group
    import plan_long
    from fit_20261218 import run, t, torch, require, file_sha, load

    require(arm in ("L0", "L1", "L2"), f"unknown arm {arm}")
    require(torch.cuda.is_available() and torch.cuda.get_device_name() == DEVICE, "wrong CUDA device")
    require(torch.cuda.is_bf16_supported(), "bf16 not supported")

    verify_transfer(work_root, file_sha, require)
    plan_path = work_root / "results/recall-candidates-20261221/plan.json"
    plan_sha = file_sha(plan_path)
    require(plan_sha == expected_plan_sha, f"plan.json sha mismatch: {plan_sha} != {expected_plan_sha}")
    spec = load(plan_path)

    encoded_path = work_root / "train_encoded.json"
    require(file_sha(encoded_path) == spec["data_hashes"]["train_encoded"], "train_encoded.json hash mismatch")

    run.BASE_2B = base_2b_dir
    run.check_instinct()

    raw = load(encoded_path)
    old_train = [Row(r["ids"], r["target"], "judge", r["kind"], r["key"], False) for r in raw["old_train"]]
    new_train = [Row(r["ids"], r["target"], "judge", r["kind"], r["key"], False) for r in raw["new_train"]]
    old_dev = [Row(r["ids"], r["target"], "judge", r["kind"], r["key"], True) for r in raw["old_dev"]]
    base_scores: dict[str, float] = raw["base_scores"]

    if arm == "L0":
        recipe = spec["diagnostic"]["L0"]
        train_rows = new_train
        plans = raw["l0_plans"]
        expected_sched = spec["schedule"]["L0"]
    else:
        recipe = spec["candidates"][arm]
        train_rows = old_train + new_train
        plans = raw["full_plans"]
        expected_sched = spec["schedule"]["L1_L2"]

    require(
        json.loads(json.dumps(plan_long.details_long(train_rows, plans, base_scores))) == expected_sched,
        "batch plan drift",
    )

    answers = t.lora.Answers(base_2b_dir, "v4")
    require(answers.ids == spec["model"]["words"], "wrong no/yes IDs")

    runs_dir = work_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    dest = runs_dir / recipe["run"]
    require(not dest.exists(), f"run already exists: {dest}")

    free = run.free_mib()
    require(free >= 6000, f"stop: {free} MiB free, need >= 6000")

    print(f"TRAIN {arm} pid {os.getpid()} free_mib {free} dest {dest}", flush=True)
    start = time.monotonic()
    hyper = {**spec["shared"], **recipe}
    meta = dict(
        size="2b",
        run_id=dest.name,
        recipe=spec["shared"]["version"],
        task="judge",
        arm=arm,
        model=spec["model"],
        prompt_sha256=spec["prompt_sha256"],
        environment=env_info(t, torch, run),
        hyperparameters=hyper,
        plan_sha256=plan_sha,
        data_hashes=spec["data_hashes"],
        batch_plan=expected_sched,
        free_before_load_mib=free,
        trainer="training/runs/long-20261221/fit_long.py",
        trainer_sha256=file_sha(Path(__file__)),
        fit_group_sha256=file_sha(work_root / "training/runs/group-20261220/fit_group.py"),
        rental_cost_usd=0,
        status="training",
        optimizer_steps=0,
        selected_epoch=None,
        checkpoints=[],
    )
    dest.mkdir()
    (dest / "results").mkdir()
    with (dest / "train.log").open("x", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        try:
            t.save(dest / "manifest.json", meta)
            print(arm, meta["environment"], meta["hyperparameters"], flush=True)
            torch.cuda.reset_peak_memory_stats()
            net, params = run.fresh("2b")
            optimizer = torch.optim.AdamW(params.values(), lr=t.RATE, weight_decay=0.0)
            expected_pairs = len(train_rows)
            expected_total_steps = recipe["steps"]

            for epoch, plan in enumerate(plans, 1):
                net.train()
                seen = 0
                for step, units in enumerate(plan, 1):
                    indices = [i for unit in units for i in unit]
                    rows = [train_rows[i] for i in indices]
                    b_vals = [base_scores.get(r.key, math.nan) for r in rows] if recipe.get("w_kl", 0) else None
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = t.lora.last_logits(net, answers, [r.ids for r in rows])
                        loss = objective_long(logits, answers, [r.target for r in rows], units, hyper, b_vals)
                    number = loss.item()
                    require(math.isfinite(number), f"nonfinite loss {epoch}/{step}")
                    loss.backward()
                    del logits, loss
                    if step == 1:
                        print("gradients", run.check_gradients(params, "2b"), flush=True)
                    grads = [p.grad for p in params.values()]
                    require(all(g is not None for g in grads), "missing gradient")
                    norm = torch.stack(torch._foreach_norm(grads)).norm().item()
                    require(math.isfinite(norm) and norm > 0, f"abnormal gradients {epoch}/{step}")
                    del grads
                    optimizer.step()
                    seen += len(rows)
                    meta["optimizer_steps"] += 1
                    if step == 1 or step % 100 == 0 or step == len(plan):
                        print(
                            f"epoch {epoch}/3 batch {step}/{len(plan)} seen {seen}/{expected_pairs} "
                            f"loss {number:.6f} norm {norm:.6f} elapsed {time.monotonic()-start:.1f}s",
                            flush=True,
                        )
                require(seen == expected_pairs, f"epoch coverage {seen} != {expected_pairs}")
                optimizer.zero_grad(set_to_none=True)
                require(file_sha(plan_path) == expected_plan_sha, "plan changed mid-run")
                rec = fit.checkpoint("2b", dest, epoch, net, answers, old_dev)
                rec.update(pairs=seen, steps=len(plan))
                meta["checkpoints"].append(rec)
                t.save(dest / "manifest.json", meta)
                rec["consistency"] = fit_group.reload_adapter(dest, rec, params, net, answers, old_dev)
                print("saved and reloaded", epoch, rec["consistency"], flush=True)
                t.save(dest / "manifest.json", meta)

            meta.update(
                train_peak_mib=torch.cuda.max_memory_allocated() / run.MIB,
                train_peak_reserved_mib=torch.cuda.max_memory_reserved() / run.MIB,
            )
            require(
                meta["optimizer_steps"] == expected_total_steps and len(meta["checkpoints"]) == 3,
                "incomplete training",
            )
            del net, params, optimizer
            gc.collect()
            torch.cuda.empty_cache()

            meta.update(status="replaying")
            t.save(dest / "manifest.json", meta)
            for rec in meta["checkpoints"]:
                gc.collect()
                torch.cuda.empty_cache()
                rec["fresh_reload"] = fit.replay("2b", dest, rec, answers, old_dev)
                print("fresh reload", rec["epoch"], rec["fresh_reload"], flush=True)

            require(file_sha(plan_path) == expected_plan_sha, "plan changed")
            require(meta["trainer_sha256"] == file_sha(Path(__file__)), "trainer changed")
            fit.save(dest / "dev.json", dict(epochs=meta["checkpoints"], selected_epoch=None))
            meta.update(status="awaiting_selection", dev_sha256=file_sha(dest / "dev.json"))
        except BaseException:
            meta.update(status="failed")
            traceback.print_exc()
            raise
        finally:
            meta["elapsed_seconds"] = time.monotonic() - start
            t.save(dest / "manifest.json", meta)
    print(f"COMPLETED {arm} elapsed={meta['elapsed_seconds']:.1f}s peak_alloc={meta.get('train_peak_mib'):.1f}MiB peak_res={meta.get('train_peak_reserved_mib'):.1f}MiB", flush=True)


def main() -> None:
    if len(sys.argv) != 5 or sys.argv[1] not in ("L0", "L1", "L2"):
        raise SystemExit("usage: fit_long.py <L0|L1|L2> <work_root> <base_2b_dir> <plan_sha256>")
    run_arm(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])


if __name__ == "__main__":
    main()
