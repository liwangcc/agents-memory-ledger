"""Run the two preflighted recipes. Leave all checkpoints unselected for dev review."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import gc
import math
from pathlib import Path
import shutil
import time
import traceback

import recall_20261218 as run
from safetensors.torch import load_file, save_file
from scenario_keywords import ROOT, load, require, save
from scenario_train import RACE
from v4_data import file_sha

t, torch = run.t, run.torch
OUTPUT = {"0.6b": "judge-q3r-0.6b-20261218-1", "2b": "judge-instinct-2b-20261218-1"}
RECEIPTS = {
    "0.6b": "482de17511347eb0a078a60693bcc435c360365d15597d6588a3729498ddc02d",
    "2b": "889e1cc09aa1095507ad53acc7193ea18dd42ed32002c3d00ad05a0c2010a9bf",
}


def receipt(size):
    path = run.RUNS / "preflight-20261218" / f"{size}.json"
    require(file_sha(path) == RECEIPTS[size], "preflight receipt changed")
    record = load(path)
    require(record["status"] == "passed" and record["optimizer_steps"] == record["checkpoints"] == 0,
            "unsuccessful probe")
    return record


def inventory():
    paths = sorted((RACE / "finetune/data").glob("lib_*.json"))
    require(len(paths) == 30, "expected 30 source libraries")
    files = [dict(path=t.path_name(p), sha256=file_sha(p), pairs=864, rows=36, facts=24) for p in paths]
    recall = ROOT / "training/recall"
    for name, pairs in (("task-v2/reviewed/rows.jsonl", 3612), ("scenario-v1/b1/v2-keywords.jsonl", 3612),
                        ("scenario-v1/b2/pairs.jsonl", 3000), ("new-20261218/sealed/pairs.jsonl", 1290)):
        path = recall / name
        files.append(dict(path=t.path_name(path), sha256=file_sha(path), pairs=pairs,
                          rows=len(path.read_bytes().splitlines())))
    plan = recall / "task-v2/history-20261214.json"
    return dict(files=files, history_sha256=file_sha(plan), history_changes=len(load(plan)["changes"]),
                excluded_t12=24, dropped_in_history_review=25, keyword_overlay="task-v2 only")


def prepare(size):
    record = receipt(size)
    answers, rows, plans, _, data = run.inputs(size)
    signature = run.signature(size, data, run.environment(size))
    for key, value in signature.items():
        require(value == record[key], f"{size} differs from preflight: {key}")
    require(shutil.disk_usage(run.RUNS).free >= 2 * 1024**3, "less than 2 GiB disk space")
    sources = inventory()
    return signature, sources, answers, rows, plans


def export_instinct(path):
    """Strip only the PEFT wrapper prefix. The on-device adapter uses alpha/r = 1."""
    weights = load_file(path / "adapter_model.safetensors", device="cpu")
    keys = {f"model.layers.{i}.mlp.{proj}.lora_{letter}.weight"
            for i in range(24) for proj in run.SPECS["2b"]["targets"] for letter in "AB"}
    prefix = "base_model.model."
    require(set(weights) == {prefix + k for k in keys}, "unexpected 2B adapter key set")
    save_file({k: weights[prefix + k] for k in sorted(keys)}, path / "instinct.safetensors")


def checkpoint(size, dest, epoch, net, answers, dev):
    path = dest / f"epoch-{epoch}"
    path.mkdir()
    net.eval()
    net.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
    files = ["adapter_model.safetensors", "adapter_config.json", "internal.json"]
    if size == "2b":
        export_instinct(path)
        files.append("instinct.safetensors")
    gaps = t.score(net, answers, dev, 16)
    metrics = t.metrics(dev, gaps)
    scores = [dict(id=r.key, y=r.target, value=float(v)) for r, v in zip(dev, gaps, strict=True)]
    reference = t.dev_reference(dev[:100], t.score(net, answers, dev[:100], 16))
    save(path / "internal.json", dict(epoch=epoch, scores=scores, reference=reference, micro=16))
    return dict(epoch=epoch, metrics=metrics, files={name: file_sha(path / name) for name in files})


def verify_files(dest, rec):
    path = dest / f"epoch-{rec['epoch']}"
    for name, expected in rec["files"].items():
        require(file_sha(path / name) == expected, f"changed checkpoint: {path / name}")
    return path


def replay(size, dest, rec, answers, dev):
    path = verify_files(dest, rec)
    frozen = load(path / "internal.json")
    model = t.PeftModel.from_pretrained(t.lora.load_base(run.base(size)), path, local_files_only=True)
    current = t.dev_reference(dev[:100], t.score(model, answers, dev[:100], 16))
    require(len(current) == 100 and [r["id"] for r in current] == [r["id"] for r in frozen["reference"]],
            "inconsistent dev IDs")
    diffs = [abs(a["score"] - b["score"]) for a, b in zip(current, frozen["reference"], strict=True)]
    require(all(d <= 1e-3 for d in diffs), "dev replay mismatch")
    return dict(passed=True, n=100, max_absolute_difference=max(diffs))


def fit(size, dest, meta, answers, rows, plans, dev):
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    net, params = run.fresh(size)
    opt = torch.optim.AdamW(params.values(), lr=t.RATE, weight_decay=0.0)
    for epoch, batches in enumerate(plans, 1):
        net.train()
        seen = 0
        for step, batch in enumerate(batches, 1):
            opt.zero_grad(set_to_none=True)
            loss = run.backward(net, answers, rows, batch).item()
            require(math.isfinite(loss), f"nonfinite loss at {epoch}/{step}")
            if step == epoch == 1:
                print("initial gradients", run.check_gradients(params, size), flush=True)
            opt.step()
            seen += len(batch)
            meta["optimizer_steps"] += 1
            if step == 1 or step % 50 == 0 or step == len(batches):
                print(f"epoch {epoch}/3 batch {step}/{len(batches)} seen {seen} loss {loss:.6g} "
                      f"elapsed {time.monotonic() - start:.1f}s", flush=True)
        require(seen == 30434, "incomplete epoch")
        opt.zero_grad(set_to_none=True)
        rec = checkpoint(size, dest, epoch, net, answers, dev)
        rec.update(pairs=seen, steps=len(batches))
        meta["checkpoints"].append(rec)
        t.save(dest / "manifest.json", meta)
        print("saved", epoch, rec["metrics"]["log_loss"], flush=True)
    meta.update(train_peak_mib=torch.cuda.max_memory_allocated() / run.MIB,
                train_peak_reserved_mib=torch.cuda.max_memory_reserved() / run.MIB)


def train(size):
    dest = run.RUNS / OUTPUT[size]
    require(not dest.exists(), f"refusing to reuse {dest}")
    start = time.monotonic()
    signature, sources, answers, rows, plans = prepare(size)
    dev = [r for r in rows if r.dev]
    available = run.free_mib()
    probe = receipt(size)
    required = math.ceil(probe["peak_reserved_mib"] + probe["adam_moments_estimate_mib"] + 512)
    require(available >= required, f"stop: {available} MiB free, need {required} MiB before loading {size}")
    meta = dict(signature, run_id=dest.name, recipe="judge-20261218-v1", task="judge",
                input_files=sources, preflight_sha256=RECEIPTS[size], free_before_load_mib=available,
                trainer=t.path_name(Path(__file__)), trainer_sha256=file_sha(Path(__file__)),
                commit=t.git("rev-parse", "HEAD"),
                dirty=bool(t.git("status", "--porcelain", "--", "training", "src", "docs/TRAINING.md")),
                rental_cost_usd=0, status="training", optimizer_steps=0, selected_epoch=None, checkpoints=[])
    dest.mkdir()
    print("Training log", dest / "train.log", flush=True)
    with (dest / "train.log").open("x", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        try:
            t.save(dest / "manifest.json", meta)
            print(size, meta["environment"], meta["hyperparameters"], flush=True)
            fit(size, dest, meta, answers, rows, plans, dev)
            require(meta["optimizer_steps"] == 5712 and len(meta["checkpoints"]) == 3, "incomplete training")
            meta.update(status="replaying")
            t.save(dest / "manifest.json", meta)
            for rec in meta["checkpoints"]:
                gc.collect()
                torch.cuda.empty_cache()
                rec["consistency"] = replay(size, dest, rec, answers, dev)
                print("replayed", rec["epoch"], rec["consistency"], flush=True)
            save(dest / "dev.json", dict(epochs=meta["checkpoints"], selected_epoch=None))
            meta.update(status="awaiting_selection", dev_sha256=file_sha(dest / "dev.json"))
        except BaseException:
            meta.update(status="failed")
            traceback.print_exc()
            raise
        finally:
            meta["elapsed_seconds"] = time.monotonic() - start
            t.save(dest / "manifest.json", meta)
    verify(size)


def verify(size):
    dest = run.RUNS / OUTPUT[size]
    meta = load(dest / "manifest.json")
    require(meta["size"] == size and meta["status"] == "awaiting_selection" and meta["selected_epoch"] is None
            and meta["optimizer_steps"] == 5712 and meta["preflight_sha256"] == RECEIPTS[size]
            and file_sha(dest / "dev.json") == meta["dev_sha256"], "run did not reach handoff")
    require(load(dest / "dev.json") == dict(epochs=meta["checkpoints"], selected_epoch=None), "dev drift")
    require([r["epoch"] for r in meta["checkpoints"]] == [1, 2, 3], "missing checkpoint")
    for rec in meta["checkpoints"]:
        path = verify_files(dest, rec)
        check = rec["consistency"]
        require(rec["pairs"] == 30434 and rec["steps"] == 1904 and rec["metrics"]["n"] == 3339
                and len(load(path / "internal.json")["scores"]) == 3339 and check["passed"] and check["n"] == 100
                and check["max_absolute_difference"] <= 1e-3, "incomplete or inconsistent checkpoint")
    print("VERIFIED", size, "5712 steps, 3 checkpoints, awaiting_selection", dest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="op", required=True)
    for op in ("ready", "train", "verify"):
        cmd = commands.add_parser(op)
        cmd.add_argument("size", choices=OUTPUT)
        if op == "train":
            cmd.add_argument("--confirmed", action="store_true", required=True)
    args = parser.parse_args()
    if args.op == "ready":
        require(not (run.RUNS / OUTPUT[args.size]).exists(), "run directory already exists")
        prepare(args.size)
        print("READY", args.size, "preflight matched, no weights loaded")
    elif args.op == "verify":
        verify(args.size)
    else:
        train(args.size)


if __name__ == "__main__":
    main()
