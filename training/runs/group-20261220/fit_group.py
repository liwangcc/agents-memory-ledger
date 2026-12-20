"""G1/G2. No resume. Each process owns one fresh 2B base and one adapter."""
from contextlib import redirect_stderr, redirect_stdout
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import fit_20261218 as fit
from fit_20261218 import run, t, torch, require, file_sha, load
from plan import ROOT, PLAN, batches, details

PLAN_SHA = "bcdab66d79e656cf9d9347e4af1f26afdee3321c52824f9408c0962e4a7c0a70"


def pinned():
    require(file_sha(PLAN) == PLAN_SHA, "preregistration changed")
    spec = load(PLAN)
    for k, v in spec["hashes"].items():
        require(file_sha(ROOT / k) == v, "changed source " + k)
    import profile_replay
    profile_replay.verified()
    return spec


def objective(logits, answers, labels, groups, recipe):
    """Full-vocabulary CE. Each auxiliary term is the mean over mixed chunks in this batch."""
    y = torch.tensor([answers.ids[v] for v in labels], device=logits.device)
    loss = torch.nn.functional.cross_entropy(logits.float(), y)
    scores = logits[:, answers.ids[1]].float() - logits[:, answers.ids[0]].float()
    offset, lists, pairs = 0, [], []
    for group in groups:
        end = offset + len(group)
        ys = labels[offset:end]
        chunk = scores[offset:end]
        if 0 < sum(ys) < len(ys):
            pos = [i for i, y in enumerate(ys) if y]
            lists.append(-chunk.log_softmax(0)[pos].mean())
            if recipe["w_pair"]:
                neg = [i for i, y in enumerate(ys) if not y]
                pairs.append((recipe["margin"] - chunk[pos, None] + chunk[None, neg]).relu().mean())
        offset = end
    require(offset == len(labels), "chunk offsets")
    if lists:
        loss = loss + recipe["w_group"] * torch.stack(lists).mean()
    if pairs:
        loss = loss + recipe["w_pair"] * torch.stack(pairs).mean()
    return loss


def inputs():
    spec = pinned()
    signature, sources, answers, rows, _ = fit.prepare("2b")
    train, dev = ([r for r in rows if r.dev == flag] for flag in (False, True))
    plans = [batches(train, epoch) for epoch in range(3)]
    require(json.loads(json.dumps(details(train, plans))) == spec["schedule"], "batch plan drift")
    require(signature["data"]["encoded_rows_sha256"] == spec["encoded"] and
            signature["model"] == spec["model"] and signature["prompt_sha256"] == spec["prompt_sha256"],
            "input signature drift")
    return spec, signature, sources, answers, train, dev, plans


@torch.no_grad()
def reload_adapter(dest, rec, params, net, answers, dev):
    path = fit.verify_files(dest, rec)
    state = fit.load_file(path / "adapter_model.safetensors", device="cpu")
    for name, p in params.items():
        value = state.pop(name.replace(".default.weight", ".weight"))
        require(value.shape == p.shape and value.dtype == p.dtype, "unexpected saved tensor")
        p.copy_(value)
    require(not state, "unexpected checkpoint tensors")
    expected = load(path / "internal.json")["reference"]
    actual = t.dev_reference(dev[:100], t.score(net, answers, dev[:100], 16))
    require(len(actual) == len(expected) == 100 and [r["id"] for r in actual] == [r["id"] for r in expected],
            "dev order changed")
    diffs = [abs(a["score"]-b["score"]) for a, b in zip(actual, expected, strict=True)]
    require(all(d <= .001 for d in diffs), "adapter reload mismatch")
    return dict(n=100, passed=True, max_absolute_difference=max(diffs))


def train(dest, meta, answers, train_rows, dev, plans, start):
    torch.cuda.reset_peak_memory_stats()
    net, params = run.fresh("2b")
    optimizer = torch.optim.AdamW(params.values(), lr=t.RATE, weight_decay=0.)
    for epoch, plan in enumerate(plans, 1):
        net.train()
        seen = 0
        for step, units in enumerate(plan, 1):
            indices = [i for unit in units for i in unit]
            rows = [train_rows[i] for i in indices]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = t.lora.last_logits(net, answers, [r.ids for r in rows])
                loss = objective(logits, answers, [r.target for r in rows], units, meta["hyperparameters"])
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
            if step == 1 or step % 50 == 0 or step == len(plan):
                print(f"epoch {epoch} batch {step}/{len(plan)} seen {seen} loss {number:.6f} "
                      f"norm {norm:.6f} elapsed {time.monotonic()-start:.1f}s", flush=True)
        require(seen == 30434, "epoch coverage")
        optimizer.zero_grad(set_to_none=True)
        pinned()
        rec = fit.checkpoint("2b", dest, epoch, net, answers, dev)
        rec.update(pairs=seen, steps=len(plan))
        meta["checkpoints"].append(rec)
        t.save(dest / "manifest.json", meta)
        rec["consistency"] = reload_adapter(dest, rec, params, net, answers, dev)
        print("saved and reloaded", epoch, rec["consistency"], flush=True)
        t.save(dest / "manifest.json", meta)
    meta.update(train_peak_mib=torch.cuda.max_memory_allocated()/run.MIB,
                train_peak_reserved_mib=torch.cuda.max_memory_reserved()/run.MIB)


def main(arm):
    print("TRAIN", arm, "pid", os.getpid(), flush=True)
    start = time.monotonic()
    spec, signature, sources, answers, train_rows, dev, plans = inputs()
    recipe = spec["candidates"][arm]
    dest = run.RUNS / recipe["run"]
    require(not dest.exists(), "run already exists")
    probe = fit.receipt("2b")
    need = math.ceil(probe["peak_reserved_mib"] + probe["adam_moments_estimate_mib"] + 512)
    free = run.free_mib()
    require(free >= need, f"stop: {free} MiB free, need {need}")
    signature["hyperparameters"] = {**spec["shared"], **recipe}
    meta = dict(signature, run_id=dest.name, recipe=spec["shared"]["version"], task="judge", arm=arm,
                input_files=sources, plan_sha256=PLAN_SHA, batch_plan=spec["schedule"],
                preflight_sha256=fit.RECEIPTS["2b"], free_before_load_mib=free,
                trainer=t.path_name(Path(__file__)), trainer_sha256=file_sha(Path(__file__)),
                commit=t.git("rev-parse", "HEAD"), dirty=bool(t.git("status", "--porcelain", "--", "training", "src",
                                                                 "docs/TRAINING.md")), rental_cost_usd=0,
                status="training", optimizer_steps=0, selected_epoch=None, checkpoints=[])
    dest.mkdir()
    with (dest / "train.log").open("x", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        try:
            t.save(dest / "manifest.json", meta)
            print(arm, meta["environment"], meta["hyperparameters"], flush=True)
            train(dest, meta, answers, train_rows, dev, plans, start)
            require(meta["optimizer_steps"] == 5709 and len(meta["checkpoints"]) == 3, "incomplete training")
            meta.update(status="replaying")
            t.save(dest / "manifest.json", meta)
            for rec in meta["checkpoints"]:
                gc.collect()
                torch.cuda.empty_cache()
                rec["fresh_reload"] = fit.replay("2b", dest, rec, answers, dev)
                print("fresh reload", rec["epoch"], rec["fresh_reload"], flush=True)
            pinned()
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
    print("COMPLETED", arm, meta["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        inputs()
        print("INPUTS CHECKED")
    elif sys.argv[1] in ("G1", "G2"):
        main(sys.argv[1])
    else:
        raise ValueError("expected G1, G2 or check")
