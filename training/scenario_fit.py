"""B2 training runner. The optimizer loop is byte-checked against the immutable B1 recipe."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import redirect_stdout, redirect_stderr
import gc
from pathlib import Path
import time

import scenario_data as sd
from scenario_keywords import SPEC, ROOT, require, load, save
from scenario_train import encoded, fingerprint
from task_recall import lines, sha
from v4_data import BASE_SHA, REVISION, file_sha, row_hashes

B2 = SPEC / "b2"
LOCK = B2 / "selection-lock.json"
PAIRS = B2 / "pairs.jsonl"


def material(base, registration):
    import train as t
    ans, original, source, prior = encoded(base, registration["b1"]["keyword_sha256"])
    require(fingerprint(source) == registration["b1"], "B1 inputs changed")
    extra = list(sd.read_lines(PAIRS, registration["pairs_sha256"]))
    require(len(extra) == 3000 and len({r["key"] for r in extra}) == len(extra), "scene coverage")
    prompts = [t.judge_prompt(r["q"], r["doc"]) for r in extra]
    token = ans.tokenizer(prompts, add_special_tokens=False, verbose=False)["input_ids"]
    require(sha(lines(token)) == registration["encoding"]["sha256"] and max(map(len, token)) <= 512,
            "changed prompt or tokenizer")
    index = defaultdict(lambda: defaultdict(list))
    dev, data = set(), list(original)
    for split in ("train", "dev"):
        for r, ids in zip(extra, token, strict=True):
            if r["split"] != split:
                continue
            prefix, scene, qid, _ = r["key"].split("/")
            require(prefix == "scenario-v1" and r["y"] in (0, 1), "bad scene pair")
            if split == "train":
                index[scene][qid].append(len(data))
            else:
                dev.add(scene)
            data.append(t.Example(ids, r["y"], "judge", "scenario-v1", r["key"], split == "dev"))
    require(len(index) == 180 and len(dev) == 20 and dev.isdisjoint(index) and len(data) == 32483,
            "incomplete or mixed splits")
    plan, batches_info = [], []
    train_ids = [i for i, x in enumerate(data) if not x.dev]
    for old, (batches, longest) in zip(prior, sd.schedules(prior, index, seed=0), strict=True):
        require([b for b in batches if b[0] < len(original)] == old and
                sorted(i for b in batches for i in b) == train_ids and all(0 < len(b) <= 16 for b in batches),
                "old order, batch size or training coverage drift")
        plan.append(batches)
        batches_info.append(dict(steps=len(batches), longest_new_segment=longest,
                                 sha256=sha(lines([[data[i].key for i in b] for b in batches]))))
    info = dict(registration=registration, encoded_rows_sha256=row_hashes(data), schedule=batches_info,
                counts=dict(train=len(train_ids), dev=len(data)-len(train_ids)), seed=0)
    return ans, data, info, plan


def checked(base, lock):
    require(lock["stage"] == "b2" and lock["seed"] == 0, "wrong stage")
    for name, digest in lock["trainer_files"].items():
        require(file_sha(ROOT / name) == digest, f"trainer drift: {name}")
    result = material(base, lock["inputs"]["registration"])
    require(result[2] == lock["inputs"], "training data drift")
    return result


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
    meta = dict(run_id=run.name, recipe="judge-scenario-v1", variant="b2", task="judge", seed=0,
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
    p.add_argument("op", choices=("check", "fresh"))
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--lock-sha", required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    import train
    train.set_seed(0)
    require(file_sha(LOCK) == args.lock_sha, "unexpected lock")
    record = load(LOCK)
    prepared = checked(args.base.resolve(), record)
    print(prepared[2], flush=True)
    if args.op == "fresh":
        args.out.mkdir(parents=True, exist_ok=False)
        with (args.out / "train.log").open("x", encoding="utf-8") as f, redirect_stdout(f), redirect_stderr(f):
            train_fresh(args.base.resolve(), args.out, record, *prepared)
