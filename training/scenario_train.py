"""Fresh scenario-v1 runs. Archives all epochs without consulting acceptance data."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
import gc
import json
from pathlib import Path
import time
import zipfile

from scenario_keywords import B1, ROOT, WORK, load, render, require, save, sealed
import task_recall as v2
from v4_data import BASE_SHA, LEGACY_SHA, REVISION, check_base, check_parity, file_sha, row_hashes

ORIGINAL = ROOT / "benchmarks/results/task-v2/ledger-3080-history-20261218.zip"
ORIGINAL_SHA = "e005db0bc452bd96d4f06275630c820b64fe49ce874876df22ce75e5aa8cf0ed"
RACE = ROOT / "replay" if (ROOT / "replay").is_dir() else v2.RACE
LOCK = B1 / "selection-lock-4060-20261218.json"
EXTRA = ("training/scenario_keywords.py", "training/scenario_train.py",
         "training/recall/scenario-v1/b1/v2-keywords.jsonl", LOCK.relative_to(ROOT).as_posix())


def encoded(base, keyword_sha):
    import train as t
    from history_review import AFTER

    check_base(base)
    check_parity(v2.HERE / "parity.json")
    require(file_sha(ROOT / "models/recall-lora/adapter.safetensors") == LEGACY_SHA, "unexpected LIVE")
    ans = t.lora.Answers(base, "v4")
    original, source = t.task_data(ans, RACE, v2.REVIEWED, "fresh", True)
    require(source["encoded_rows_sha256"] == AFTER and source["truncated"]["judge"] == 0,
            "unexpected original inputs")
    rows, _ = v2.sealed(v2.REVIEWED)
    entries = sealed(rows, B1 / "v2-keywords.jsonl", keyword_sha)
    prompts = {}
    for r in rows:
        doc = render(r["fact"], entries[r["id"]])
        for field in v2.LABELS:
            prompts[f"task-v2/{r['id']}/{field}"] = t.judge_prompt(r[field], doc)
    tokens = ans.tokenizer(list(prompts.values()), add_special_tokens=False, verbose=False)["input_ids"]
    lengths = list(map(len, tokens))
    require(len(tokens) == 3612 and max(lengths) <= 512, "truncated or missing task-v2 inputs")
    pending = dict(zip(prompts, tokens, strict=True))
    data = [replace(x, ids=pending.pop(x.key)) if x.key.startswith("task-v2/") else x for x in original]
    require(not pending and len(data) == 29483, "overlay coverage mismatch")
    train = [i for i, x in enumerate(data) if not x.dev]
    rng = t.np.random.default_rng(t.SEED)
    # Keep the old, pre-overlay lengths in the shuffle, and use new tokens only in the forward pass.
    schedules = [t.buckets(original, train, rng) for _ in range(t.EPOCHS)]
    batch_hashes = []
    for batches in schedules:
        require(len(batches) == 1660 and sorted(i for b in batches for i in b) == train, "wrong epoch")
        batch_hashes.append(v2.sha(v2.lines([[data[i].key for i in b] for b in batches])))
    source.update(pre_overlay=AFTER, encoded_rows_sha256=row_hashes(data), keyword_sha256=keyword_sha,
                  batch_id_sha256=batch_hashes, max_overlay_tokens=max(lengths))
    return ans, data, source, schedules


def fingerprint(source):
    return {key: source[key] for key in ("encoded_rows_sha256", "split_sha256", "keyword_sha256",
                                         "counts", "truncated", "batch_id_sha256", "max_overlay_tokens")}


def check_lock(lock, source):
    require(lock["stage"] == "b1" and lock["inputs"] == fingerprint(source), "wrong training freeze")
    for name, digest in lock["trainer_files"].items():
        require(file_sha(ROOT / name) == digest, f"changed trainer file {name}")


def package(dest, lock_path=LOCK):
    require(file_sha(ORIGINAL) == ORIGINAL_SHA, "original package changed")
    lock = load(lock_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ORIGINAL) as z:
        names = z.namelist()
        require(not set(names).intersection(EXTRA), "conflicting entries")
        for name, expected in lock["trainer_files"].items():
            data = z.read(name) if name in names else (ROOT / name).read_bytes()
            require(v2.sha(data) == expected, f"package drift at {name}")
        require(file_sha(B1 / "v2-keywords.jsonl") == lock["inputs"]["keyword_sha256"], "overlay drift")
        with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED) as out:
            for name in names:
                out.writestr(name, z.read(name))
            for name in EXTRA:
                out.write(lock_path if name == EXTRA[-1] else ROOT / name, name)
    print(dest, file_sha(dest))


def train_fresh(base, run, lock, ans, data, source, schedules):
    import train as t
    from train import torch
    require((t.SEED, t.BATCH, t.EPOCHS, t.RATE) == (0, 16, 3, 2e-4), "training defaults changed")
    require(t.versions() == lock["trainer_versions"] and torch.cuda.get_device_name() == lock["trainer_device"],
            "trainer environment differs from lock")
    start = time.monotonic()
    model = t.lora.load_base(base)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    targets = ["q_proj", "v_proj"]
    model = t.get_peft_model(model, t.LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=16,
                                               lora_dropout=0, target_modules=targets))
    require(t.check_layers(model, True, 28) == [2]*28, "wrong LoRA coverage")
    params = [p for p in model.parameters() if p.requires_grad]
    require(sum(p.numel() for p in params) == 2293760, "wrong trainable parameter count")
    opt = torch.optim.AdamW(params, lr=t.RATE, weight_decay=0.0)
    dev = [r for r in data if r.dev]
    labels = torch.tensor([x.target for x in data], dtype=torch.long, device=model.device)
    answers = torch.tensor(ans.ids, device=model.device)
    h = dict(rank=16, alpha=16, dropout=0, target_modules=targets, effective_batch=16, micro_batch=16,
             grad_accum=1, epochs=3, lr=t.RATE, optimizer="AdamW", weight_decay=0, schedule="constant",
             precision="bf16", loss="full_vocabulary_CE", total_steps=sum(map(len, schedules)),
             shuffle_seed=0, judge_training_readings=["strict"], max_tokens=512, init="fresh")
    meta = dict(run_id=run.name, recipe="judge-scenario-v1", variant="b1", task="judge", seed=0,
                lock_sha256=file_sha(LOCK), data=source, hyperparameters=h, versions=t.versions(),
                base_sha256=BASE_SHA, base_revision=REVISION, prompt_sha256=t.prompt_hashes("v4"),
                gpu=torch.cuda.get_device_name(), status="training", checkpoints=[])
    t.save(run / "manifest.json", meta)
    print("Start", meta["gpu"], h, flush=True)
    torch.cuda.reset_peak_memory_stats()
    micro = 16
    for epoch, batches in enumerate(schedules, 1):
        model.train()
        for step, batch in enumerate(batches, 1):
            while True:
                opt.zero_grad(set_to_none=True)
                try:
                    for pos in range(0, len(batch), micro):
                        indices = batch[pos:pos+micro]
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            logits = t.lora.last_logits(model, ans, [data[i].ids for i in indices])
                            y = answers[labels[indices]]
                            loss = torch.nn.functional.cross_entropy(logits, y, reduction="sum") / len(batch)
                        loss.backward()
                        del logits, loss
                    break
                except torch.OutOfMemoryError:
                    if micro != 16:
                        raise
                    micro = 8
                    h.update(micro_batch=8, grad_accum=2)
                    print("OOM, retrying 8 x 2", epoch, step, flush=True)
            opt.step()
            if step == 1 or step % 50 == 0 or step == len(batches):
                print(f"epoch {epoch}/3 batch {step}/{len(batches)} elapsed {time.monotonic()-start:.1f}s", flush=True)
        model.eval()
        path = run / f"epoch-{epoch}"
        model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
        gaps = t.score(model, ans, dev, micro)
        scores = [dict(id=r.key, y=r.target, value=float(v)) for r, v in zip(dev, gaps, strict=True)]
        first = t.dev_reference(dev[:100], t.score(model, ans, dev[:100], micro))
        save(path / "internal.json", dict(epoch=epoch, scores=scores, reference=first, micro=micro))
        rec = dict(epoch=epoch, metrics=t.metrics(dev, gaps), files={
            f: file_sha(path / f) for f in ("adapter_model.safetensors", "adapter_config.json", "internal.json")})
        meta["checkpoints"].append(rec)
        t.save(run / "manifest.json", meta)
        print("Saved", epoch, rec, flush=True)
    meta.update(train_peak_mib=torch.cuda.max_memory_allocated()/2**20, elapsed_seconds=time.monotonic()-start)
    del opt, model, params
    gc.collect()
    torch.cuda.empty_cache()
    for rec in meta["checkpoints"]:
        path = run / ("epoch-%s" % rec["epoch"])
        frozen = load(path / "internal.json")
        model = t.PeftModel.from_pretrained(t.lora.load_base(base), path, local_files_only=True)
        actual = t.dev_reference(dev[:100], t.score(model, ans, dev[:100], frozen["micro"]))
        diffs = [abs(x["score"]-y["score"]) for x, y in zip(actual, frozen["reference"], strict=True)]
        require(len(diffs) == 100 and all(d <= .001 for d in diffs), "same-host consistency failed")
        rec["consistency"] = dict(n=len(diffs), max_absolute_difference=max(diffs), passed=True,
                                  adapter_sha256=rec["files"]["adapter_model.safetensors"])
        del model
        gc.collect()
        torch.cuda.empty_cache()
    meta.update(status="awaiting_selection", selected_epoch=None)
    t.save(run / "manifest.json", meta)
    print("All epochs independently verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("pack", "check", "fresh"))
    p.add_argument("--base", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.op == "pack":
        package(args.out)
    else:
        import train
        train.set_seed(0)
        record = load(LOCK)
        material = encoded(args.base.resolve(), record["inputs"]["keyword_sha256"])
        check_lock(record, material[2])
        print(json.dumps(fingerprint(material[2])), flush=True)
        if args.op == "fresh":
            args.out.mkdir(parents=True, exist_ok=False)
            with (args.out / "train.log").open("x", encoding="utf-8") as f, redirect_stdout(f), redirect_stderr(f):
                train_fresh(args.base.resolve(), args.out, record, *material)
