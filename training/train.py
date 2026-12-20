"""Train the local keep, judge or mixed student according to docs/TRAINING.md."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from dataclasses import dataclass
import hashlib
import importlib.metadata as metadata
import inspect
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
import unicodedata

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import get_cosine_schedule_with_warmup, set_seed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from keeping import lora
from reranker_prompt import keep_prefix, pair_prefix, sidecar_literals

SEED, BATCH, EPOCHS, RATE = 0, 16, 3, 2e-4
SEMANTIC = ROOT / "src/agents_memory_ledger/engine/semantic"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def path_name(path):
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


HEAD, READINGS, TAIL = sidecar_literals()


def judge_prompt(query, document, reading="strict"):
    return pair_prefix(HEAD, READINGS[reading], query) + document + TAIL


def prompt_hashes(recipe=None):
    templates = {
        "keep": keep_prefix(HEAD) + "{text}" + TAIL if recipe == "v4" else lora.PREFIX + "{text}" + lora.SUFFIX,
        **{mode: judge_prompt("{query}", "{document}", mode) for mode in READINGS},
    }
    return {mode: digest(text.encode()) for mode, text in templates.items()}


def keep_split(rows):
    """Connected components of fixed pairs and exact 5-gram Jaccard neighbors, then a stable group hash."""
    parent = list(range(len(rows)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a, b = sorted((root(i), root(j)))
        parent[b] = a

    pairs, posting, sizes = {}, defaultdict(list), []
    for i, row in enumerate(rows):
        if row["pair"] is not None:
            join(i, pairs.setdefault(row["pair"], i))
        text = " ".join(unicodedata.normalize("NFKC", row["text"]).casefold().split())
        grams = {text[p : p + 5] for p in range(max(1, len(text) - 4))}
        intersections = Counter(j for gram in grams for j in posting[gram])
        for j, common in intersections.items():
            if 5 * common >= 3 * (len(grams) + sizes[j] - common):
                join(i, j)
        for gram in grams:
            posting[gram].append(i)
        sizes.append(len(grams))
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[root(i)].append(i)
    dev = set()
    for members in groups.values():
        key = json.dumps(sorted(rows[i]["text"] for i in members), ensure_ascii=False, separators=(",", ":"))
        if int(digest(key.encode()), 16) % 10 == 0:
            dev.update(members)
    return dev, len(groups)


@dataclass
class Example:
    ids: list[int]
    target: int
    task: str
    kind: str
    key: str
    dev: bool


def dataset(task, answers, race, recipe="v1", data_round=None):
    data, files, groups = [], [], {}
    cut = Counter()

    def record(path, raw, count, **extra):
        files.append(dict(path=path_name(path), sha256=digest(raw), rows=count, **extra))

    if task in ("keep", "mixed"):
        rows = []
        sources = [("sentences.jsonl", 4000)]
        if recipe in ("v3", "v4"):
            sources.append(("corrections.jsonl", 600))
        if data_round in ("20261209", "20261209-keep-only"):
            sources.append(("paired-20261209.jsonl", 240))
        for name, count in sources:
            path = HERE / "keeping" / name
            raw = path.read_bytes()
            part = [json.loads(line) for line in raw.splitlines() if line.strip()]
            if len(part) != count or {r["label"] for r in part} != {"keep", "plain"}:
                raise ValueError(f"Unexpected keep data in {path}")
            rows.extend(part)
            record(path, raw, len(part))
        aside, groups["keep"] = keep_split(rows)
        texts = [r["text"] for r in rows]
        # encode via the deployed keep path, which reserves space for the answer and suffix.
        original = answers.tokenizer(
            [answers.prefix + t + answers.suffix for t in texts], add_special_tokens=False, verbose=False
        )["input_ids"]
        encoded = answers.encode(texts)
        cut["keep"] = sum(ids != short for ids, short in zip(original, encoded, strict=True))
        for i, (r, ids) in enumerate(zip(rows, encoded, strict=True)):
            data.append(Example(ids, int(r["label"] == "keep"), "keep", r["kind"], f"keep/{i}", i in aside))
    if task in ("judge", "mixed"):
        paths = sorted((race / "finetune/data").glob("lib_*.json"))
        if [p.stem for p in paths] != [f"lib_{n:02d}" for n in range(1, 31)]:
            raise ValueError("Pass the recall-race directory with the original 30 numbered libraries.")
        paraphrases = {}
        if data_round == "20261209":
            supplement = HERE / "recall/queries-20261209.json"
            raw = supplement.read_bytes()
            paraphrases = json.loads(raw)
            training_libraries = {p.stem for n, p in enumerate(paths, 1) if n % 10}
            if not paraphrases.keys() <= training_libraries:
                raise ValueError("Recall supplements must reference original training libraries only")
            count = sum(map(len, paraphrases.values()))
            record(supplement, raw, count * 24, messages=count, split="train")
        suffix = answers.tokenizer.encode(TAIL, add_special_tokens=False)
        for n, path in enumerate(paths, 1):
            raw = path.read_bytes()
            lib = json.loads(raw)
            aside = n % 10 == 0
            assert (len(lib["msgs"]), len(lib["facts"])) == (36, 24)
            messages = list(lib["msgs"])
            for original, query in paraphrases.get(path.stem, ()):
                if not 0 <= original < len(lib["msgs"]):
                    raise ValueError(f"Invalid source query {path.stem}/{original}")
                kind, _, wanted = lib["msgs"][original]
                messages.append((kind, query, wanted))
            items = [
                (
                    judge_prompt(q, content + ("\nKeywords: " + ", ".join(kw) if kw else "")),
                    int(key in wanted),
                    kind,
                    f"{path.stem}/{i}/{key}",
                )
                for i, (kind, q, wanted) in enumerate(messages)
                for key, content, kw in lib["facts"]
            ]
            record(path, raw, 36 * 24, split="dev" if aside else "train", messages=36, facts=24)
            encoded = answers.tokenizer([x[0] for x in items], add_special_tokens=False, verbose=False)["input_ids"]
            for ids, (_, target, kind, key) in zip(encoded, items, strict=True):
                if len(ids) > 512:
                    ids = ids[: 512 - len(suffix)] + suffix
                    cut["judge"] += 1
                data.append(Example(ids, target, "judge", kind, key, aside))
        groups["judge"] = {"train_libraries": 27, "dev_libraries": ["lib_10", "lib_20", "lib_30"]}
        assert sum(x.task == "judge" and not x.dev for x in data) == 23328 + 24 * sum(map(len, paraphrases.values()))
        cut.setdefault("judge", 0)
    source = dict(
        files=files,
        grouping=groups,
        truncated=dict(cut),
        counts={
            split: dict(Counter(x.task for x in data if x.dev == flag))
            for split, flag in (("train", False), ("dev", True))
        },
        split_sha256=digest("\n".join(f"{x.key}:{int(x.dev)}" for x in data).encode()),
    )
    if recipe == "v4" and task == "judge":
        from v4_data import FILTERED_ROUND, exclude_t12
        if data_round == FILTERED_ROUND:
            return exclude_t12(data, source)
    return data, source


def buckets(data, indices, rng):
    """Random windows of 32 batches, sorted by length within each; then shuffle whole batches."""
    shuffled = rng.permutation(indices)
    batches = []
    for p in range(0, len(shuffled), 32 * BATCH):
        window = sorted(shuffled[p : p + 32 * BATCH], key=lambda i: len(data[i].ids))
        batches.extend(window[i : i + BATCH] for i in range(0, len(window), BATCH))
    return [batches[i] for i in rng.permutation(len(batches))]


WRITER_PLAN = HERE / "keeping/writer-comparison-20261209.json"


def writer_intake(arm):
    plan = json.loads(WRITER_PLAN.read_bytes())
    raw = (ROOT / plan["intake"]["local_audit"]).read_bytes()
    if digest(raw) != plan["intake"]["local_audit_sha256"]:
        raise ValueError("Local data audit differs from preregistration")
    report = json.loads(raw)
    for name in plan["arms"][arm]["keep_files"]:
        stats = report["files"][name]
        if digest((ROOT / stats["path"]).read_bytes()) != stats["sha256"]:
            raise ValueError(f"File hash differs for {name}")
        if not all(stats.get("hard_checks", {}).values()) or not stats.get("expected_counts_match", True):
            raise ValueError(f"Data checks failed for {name}")
        if name == "Q" and not stats["done_matches"]:
            raise ValueError("Hermes digest differs")
    return plan["intake"]["local_audit_sha256"]


def writer_dataset(task, answers, race, recipe, data_round, arm):
    """Add independently grouped writer supplements to the frozen mixed-2 reminder split."""
    from v4_data import MIXED, verify_training_rows

    plan_bytes = WRITER_PLAN.read_bytes()
    plan = json.loads(plan_bytes)
    if data_round != "20261209-keep-only":
        raise ValueError("Writer comparison starts from the mixed-2 data round")
    data, source = dataset(task, answers, race, recipe, data_round)
    if recipe == "v4":
        source["original_data_audit"] = verify_training_rows(task, data, source)
    else:
        expected = json.loads((MIXED / "manifest.json").read_bytes())["data"]
        for field in ("split_sha256", "counts", "grouping"):
            if source[field] != expected[field]:
                raise ValueError(f"Mixed reference differs on {field}")
        if [f["sha256"] for f in source["files"]] != [f["sha256"] for f in expected["files"]]:
            raise ValueError("Mixed reference data changed")
    original_keep = [x for x in data if x.task == "keep"]
    original_split = digest("\n".join(f"{x.key}:{int(x.dev)}" for x in original_keep).encode())
    if original_split != plan["split"]["original_keep_split_sha256"]:
        raise ValueError("Original reminder split changed")
    if digest((ROOT / plan["spec"]["path"]).read_bytes()) != plan["spec"]["sha256"]:
        raise ValueError("Writer specification changed")
    if arm.startswith("D"):
        # Match the frozen deduplicated file as an ordered subsequence of the original rows.
        # Keeping original Example objects preserves stable IDs, pairing and fold assignments.
        dedup = plan["inputs"]["dedup"]
        raw = (ROOT / dedup["path"]).read_bytes()
        if digest(raw) != dedup["sha256"]:
            raise ValueError("Deduplicated file hash differs")
        retained = iter(map(json.loads, raw.splitlines()))
        wanted = next(retained)
        keep_ids = set()
        for i, line in enumerate((HERE / "keeping/sentences.jsonl").read_bytes().splitlines()):
            if json.loads(line) == wanted:
                keep_ids.add(f"keep/{i}")
                wanted = next(retained, None)
        if wanted is not None or len(keep_ids) != 2394:
            raise ValueError("Deduplicated file is not the expected ordered subset")
        data = [x for i, x in enumerate(data) if i >= 4000 or x.key in keep_ids]
        source["files"][0] = dict(path=dedup["path"], sha256=dedup["sha256"], rows=len(keep_ids))
        source["grouping"]["original_keep_groups_before_filter"] = source["grouping"].pop("keep")
    if arm == "R8":
        excluded = {f"lib_05/18/a{i}" for i in range(1, 25)}
        if {x.key for x in data if x.task == "judge" and not x.dev and x.key in excluded} != excluded:
            raise ValueError("Cannot locate the 24 approved R8 exclusions")
        data = [x for x in data if x.key not in excluded]
        source["exclusions"] = dict(reason="query identical to J-T/T12", pair_ids=sorted(excluded))
    for author in (k for k in plan["arms"][arm]["keep_files"] if k in plan["writers"]):
        writer = plan["writers"][author]
        path = ROOT / writer["path"]
        raw = path.read_bytes()
        if digest(raw) != writer["sha256"]:
            raise ValueError(f"Writer {author} file differs from the frozen hash")
        rows = list(map(json.loads, raw.splitlines()))
        aside, groups = keep_split(rows)
        texts = [r["text"] for r in rows]
        ids = answers.encode(texts)
        uncut = answers.tokenizer([answers.prefix + t + answers.suffix for t in texts],
                                   add_special_tokens=False, verbose=False)["input_ids"]
        source["truncated"]["keep"] += sum(x != y for x, y in zip(ids, uncut, strict=True))
        counts = [len(rows) - len(aside), len(aside)]
        if counts != plan["split"]["received_supplement_train_dev"][author]:
            raise ValueError(f"Writer {author} split differs from the frozen plan")
        source["grouping"][f"keep_{author}"] = groups
        source["files"].append(dict(path=writer["path"], sha256=writer["sha256"], rows=len(rows),
                                    writer=writer["writer"], model=writer.get("hermes_reported_model", writer["writer"])))
        for i, (r, tokens) in enumerate(zip(rows, ids, strict=True)):
            data.append(Example(tokens, int(r["label"] == "keep"), "keep", r["kind"], f"keep/{author}/{i}", i in aside))
    source["counts"] = {split: dict(Counter(x.task for x in data if x.dev == flag))
                        for split, flag in (("train", False), ("dev", True))}
    if arm == "R8" and (source["counts"]["train"]["judge"], source["counts"]["dev"]["judge"]) != (23304, 2592):
        raise ValueError("R8 recall counts differ")
    source["split_sha256"] = digest("\n".join(f"{x.key}:{int(x.dev)}" for x in data).encode())
    source["writer_comparison"] = dict(arm=arm, plan_sha256=digest(plan_bytes), spec_sha256=plan["spec"]["sha256"],
                                       original_keep_split_sha256=original_split)
    return data, source


@torch.inference_mode()
def score(model, answers, dev, micro):
    model.eval()
    values = []
    for pos in range(0, len(dev), micro):
        rows = dev[pos : pos + micro]
        logits = lora.last_logits(model, answers, [r.ids for r in rows])[:, answers.ids]
        values.extend((logits[:, 1] - logits[:, 0]).tolist())
    return np.array(values, dtype=np.float64)


def metrics(dev, gaps):
    y = np.array([r.target for r in dev])
    losses = np.logaddexp(0.0, np.where(y, -gaps, gaps))
    if not np.isfinite(losses).all():
        raise ValueError("Nonfinite dev log loss")
    wrong = (gaps >= 0) != y
    by_task = {}
    for task in sorted({r.task for r in dev}):
        mask = np.array([r.task == task for r in dev])
        by_task[task] = dict(
            n=int(mask.sum()),
            log_loss=float(losses[mask].mean()),
            hits=int((mask & (y == 1) & ~wrong).sum()),
            positives=int((mask & (y == 1)).sum()),
            false_positives=int((mask & (y == 0) & wrong).sum()),
            errors_by_kind=dict(Counter(dev[i].kind for i in np.flatnonzero(mask & wrong))),
        )
    return dict(log_loss=float(losses.mean()), correct=int((~wrong).sum()), n=len(dev), by_task=by_task)


def check_layers(model, every_layer, n_layers=24):
    counts = Counter()
    for name, module in model.named_modules():
        if hasattr(module, "lora_A"):
            match = re.search(r"\.layers\.(\d+)\.", name)
            if not match:
                raise ValueError(f"Unexpected LoRA outside language layers: {name}")
            counts[int(match[1])] += 1
    layers = [counts[i] for i in range(n_layers)]
    print("LoRA modules per language layer:", layers, flush=True)
    if model.config.num_hidden_layers != n_layers or max(counts, default=-1) >= n_layers or (every_layer and min(layers) == 0):
        raise ValueError(f"Invalid adapter coverage: {layers}")
    return layers


def kernel_info():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    out = {}
    for package, name in (
        ("flash-linear-attention", "torch_chunk_gated_delta_rule"),
        ("causal-conv1d", "causal_conv1d_fn"),
    ):
        try:
            version = metadata.version(package)
        except metadata.PackageNotFoundError:
            version = None
        fn = getattr(qwen, name, None)
        implementation = "unknown"
        while inspect.isfunction(fn):
            closure = inspect.getclosurevars(fn).nonlocals
            if "implementation" in closure:
                actual = closure["implementation"]
                implementation = f"{actual.__module__}.{actual.__name__}"
                break
            fn = getattr(fn, "__wrapped__", None)
        out[package] = {"version": version, "implementation": implementation}
    return out


def git(*args):
    result = subprocess.run(
        ["git", "-c", "safe.directory=" + str(ROOT), *args], cwd=ROOT, capture_output=True, text=True
    )
    return result.stdout.strip() if not result.returncode else None


def versions():
    return {name: metadata.version(name) for name in ("torch", "transformers", "peft")}


def dev_reference(dev, gaps):
    return [
        {"id": r.key, "task": r.task, "score": float(1 / (1 + np.exp(-g)) if r.task == "keep" else g)}
        for r, g in zip(dev[:100], gaps[:100], strict=True)
    ]


def task_data(answers, race, folder, init, history_review=False):
    from task_recall import ENCODED, LABELS, sealed, target
    from v4_data import FILTERED_ROUND, LEGACY_SHA, file_sha, row_hashes

    rows, audit = sealed(folder)
    data, source = dataset("judge", answers, race, "v4", FILTERED_ROUND)
    items = [(row, field) for row in rows for field in LABELS]
    prompts = [judge_prompt(row[field], row["fact"]) for row, field in items]
    tokens = answers.tokenizer(prompts, add_special_tokens=False, verbose=False)["input_ids"]
    for (row, field), ids in zip(items, tokens, strict=True):
        if len(ids) > 512:
            raise ValueError(f"Task input exceeds 512 tokens: {row['id']}")
        data.append(Example(ids, target(row, field), "judge", row["kind"],
                            f"task-v2/{row['id']}/{field}", row["split"] == "dev"))
    source["files"].append(dict(path=path_name(folder / "rows.jsonl"), sha256=audit["dataset_sha256"],
                                rows=len(items)))
    source.update(task_v2=dict(init=init, legacy_sha256=LEGACY_SHA if init == "resume" else None,
                               audit_sha256=file_sha(folder / "audit.json"), writer_sha256=audit["writers"]),
                  counts={s: {"judge": sum(x.dev == dev for x in data)} for s, dev in (("train", False), ("dev", True))},
                  encoded_rows_sha256=row_hashes(data),
                  split_sha256=digest("\n".join(f"{x.key}:{int(x.dev)}" for x in data).encode()))
    if "review_sha256" in audit and source["encoded_rows_sha256"] != ENCODED:
        raise ValueError("Unexpected reviewed task-v2 encoding")
    if history_review:
        from history_review import apply_review
        return apply_review(data, source)
    return data, source


def run(args):
    start = time.perf_counter()
    set_seed(SEED)
    answers = lora.Answers(args.base, args.recipe)
    if args.task_v2:
        data, source = task_data(answers, args.recall_race, args.task_v2, args.init, args.history_review)
    elif args.writer_arm:
        data, source = writer_dataset(args.task, answers, args.recall_race, args.recipe, args.data_round, args.writer_arm)
        source["writer_comparison"]["local_audit_sha256"] = args.writer_intake
    else:
        data, source = dataset(args.task, answers, args.recall_race, args.recipe, args.data_round)
    v4 = args.recipe == "v4"
    if v4 and not args.writer_arm and "mixed_2_audit" not in source:
        from v4_data import verify_training_rows
        source["mixed_2_audit"] = verify_training_rows(args.task, data, source)
    train = [i for i, x in enumerate(data) if not x.dev]
    dev = [x for x in data if x.dev]
    rng = np.random.default_rng(SEED)
    schedules = [buckets(data, train, rng) for _ in range(EPOCHS)]
    total = sum(map(len, schedules))
    model = lora.load_base(args.base)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    scope = args.targets or ("all-linear" if args.recipe == "v2" else "qv")
    targets = "all-linear" if scope == "all-linear" else ["q_proj", "v_proj"]
    if args.init == "resume":
        sys.path.insert(0, str(ROOT / "benchmarks"))
        from judge import legacy_adapter
        model = legacy_adapter(model, ROOT / "models/recall-lora")
    else:
        model = get_peft_model(
            model, LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=16, lora_dropout=0, target_modules=targets)
        )
    counts = check_layers(model, scope == "all-linear", 28 if v4 else 24)
    if args.recipe == "v3" and scope == "qv" and counts != [0, 0, 0, 2] * 6:
        raise ValueError(f"Unexpected Qwen3.5-0.8B q/v coverage: {counts}")
    model.print_trainable_parameters()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if v4 and (counts != [2] * 28 or trainable != 2293760):
        raise ValueError(f"Unexpected Qwen3-Reranker-0.6B coverage: {counts}, {trainable} trainable")
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=RATE, weight_decay=0.0)
    warm = math.ceil(total * 0.03) if args.recipe == "v2" else 0
    scheduler = get_cosine_schedule_with_warmup(opt, warm, total) if args.recipe == "v2" else None
    status = git("status", "--porcelain")
    meta = dict(
        run_id=args.out.name,
        task=args.task,
        recipe=args.recipe,
        data_round=args.data_round,
        base={"repo": "Qwen/Qwen3-Reranker-0.6B" if v4 else "Qwen/Qwen3.5-0.8B-Base", "revision": args.revision},
        script=path_name(Path(__file__).resolve()),
        script_sha256=digest(Path(__file__).read_bytes()),
        git_commit=git("rev-parse", "HEAD"),
        git_dirty=bool(status) if status is not None else None,
        data=source,
        prompt_sha256=prompt_hashes(args.recipe),
        seed=SEED,
        versions=versions(),
        kernels={} if v4 else kernel_info(),
        gpu=torch.cuda.get_device_name(),
        platform=platform.platform(),
        rental_cost=0,
        hyperparameters=dict(
            rank=16,
            alpha=32 if args.init == "resume" else 16,
            dropout=0,
            target_modules=targets,
            modules_per_layer=counts,
            trainable_parameters=trainable,
            effective_batch=BATCH,
            micro_batch=args.micro_batch,
            grad_accum=BATCH // args.micro_batch,
            epochs=EPOCHS,
            optimizer="AdamW",
            lr=RATE,
            weight_decay=0,
            warmup_steps=warm,
            schedule="cosine" if scheduler else "constant",
            total_steps=total,
            loss="binary_token_CE" if scheduler else "full_vocabulary_CE",
            precision="bf16",
            keep_max_tokens=256,
            judge_max_tokens=512,
            logits_to_keep=1,
            gradient_checkpointing=True,
            bucket_window_examples=32 * BATCH,
            shuffle_seed=SEED,
            judge_training_readings=["strict"],
            keep_prompt_answers=answers.ids,
            sampling="one visit per training example per epoch",
        ),
    )
    if v4:
        meta["section_5_2"] = args.parity_record
    save(args.out / "manifest.json", meta)
    print("Data", source["counts"], "truncated", source["truncated"], "kernels", meta["kernels"], flush=True)
    all_targets = torch.tensor([x.target for x in data], dtype=torch.long, device=model.device)
    tokens = torch.tensor(answers.ids, device=model.device)
    history = []
    micro = args.micro_batch
    torch.cuda.reset_peak_memory_stats()
    for epoch, batches in enumerate(schedules, 1):
        model.train()
        for step, batch in enumerate(batches, 1):
            while True:
                opt.zero_grad(set_to_none=True)
                try:
                    for p in range(0, len(batch), micro):
                        ix = batch[p : p + micro]
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            logits = lora.last_logits(model, answers, [data[i].ids for i in ix])
                            y = all_targets[ix]
                            if args.recipe == "v2":
                                logits = logits[:, tokens]
                            else:
                                y = tokens[y]
                            loss = torch.nn.functional.cross_entropy(logits, y, reduction="sum") / len(batch)
                        loss.backward()
                        del logits, loss
                    break
                except torch.OutOfMemoryError:
                    if micro != 16:
                        raise
                    micro = 8
            if micro != meta["hyperparameters"]["micro_batch"]:
                meta["hyperparameters"].update(micro_batch=micro, grad_accum=2)
                print("CUDA OOM: repeated effective batch with 8 x 2", flush=True)
                save(args.out / "manifest.json", meta)
            opt.step()
            if scheduler:
                scheduler.step()
            if step == 1 or step % 50 == 0 or step == len(batches):
                print(
                    f"epoch {epoch}/{EPOCHS} batch {step}/{len(batches)} elapsed {time.perf_counter() - start:.1f}s",
                    flush=True,
                )
        model.eval()
        checkpoint = args.out / f"epoch-{epoch}"
        model.save_pretrained(checkpoint, safe_serialization=True, save_embedding_layers=False)
        gaps = score(model, answers, dev, micro)
        m = metrics(dev, gaps)
        history.append(dict(epoch=epoch, **m))
        best = min(history, key=lambda h: h["log_loss"])["epoch"]
        if best == epoch:
            reference = dev_reference(dev[:100], score(model, answers, dev[:100], micro))
        save(
            args.out / "dev.json",
            dict(
                epochs=history,
                selected_epoch=best,
                selection="minimum unweighted example log loss",
                dev_first_100=reference,
            ),
        )
        print(f"epoch {epoch} dev {m} best={best}", flush=True)
    for file in (args.out / f"epoch-{best}").iterdir():
        if file.name in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy2(file, args.out / file.name)
    meta.update(
        selected_epoch=best,
        elapsed_seconds=time.perf_counter() - start,
        train_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        train_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        adapter_sha256=digest((args.out / "adapter_model.safetensors").read_bytes()),
        status="complete",
    )
    save(args.out / "manifest.json", meta)
    print("Completed", args.out, "selected epoch", best, flush=True)


def verify(args):
    meta = json.loads((args.out / "manifest.json").read_text(encoding="utf-8"))
    expected = json.loads((args.out / "dev.json").read_text(encoding="utf-8"))["dev_first_100"]
    if (args.task, args.recipe, args.revision) != (meta["task"], meta["recipe"], meta["base"]["revision"]):
        raise ValueError("Requested task, recipe or base revision differs from saved run")
    if digest((args.out / "adapter_model.safetensors").read_bytes()) != meta["adapter_sha256"]:
        raise ValueError("Adapter weights differ from the archived manifest")
    answers = lora.Answers(args.base, args.recipe)
    if args.recipe == "v4" and prompt_hashes("v4") != meta["prompt_sha256"]:
        raise ValueError("The archived prompt changed")
    archived_round = meta.get("data_round")
    if args.data_round is not None and args.data_round != archived_round:
        raise ValueError("Requested data round differs from the archived manifest")
    arm = meta["data"].get("writer_comparison", {}).get("arm")
    if args.writer_arm and args.writer_arm != arm:
        raise ValueError("Writer arm differs from the archived run")
    if "task_v2" in meta["data"]:
        saved = meta["data"]["task_v2"]
        if not args.task_v2:
            raise ValueError("Pass the sealed --task-v2 directory for verification")
        reviewed = "history_review" in meta["data"]
        if args.history_review and not reviewed:
            raise ValueError("This run did not use the historical review")
        data, source = task_data(answers, args.recall_race, args.task_v2, saved["init"], reviewed)
        if source.get("history_review") != meta["data"].get("history_review"):
            raise ValueError("History review changed")
        if source["task_v2"] != saved or source["encoded_rows_sha256"] != meta["data"]["encoded_rows_sha256"]:
            raise ValueError("Task inputs changed")
    elif args.task_v2:
        raise ValueError("This archive did not train on task-v2")
    elif arm:
        data, source = writer_dataset(args.task, answers, args.recall_race, args.recipe, archived_round, arm)
    else:
        data, source = dataset(args.task, answers, args.recall_race, args.recipe, archived_round)
    if [f["sha256"] for f in source["files"]] != [f["sha256"] for f in meta["data"]["files"]]:
        raise ValueError("Training data contents differ from the archived manifest")
    if source["split_sha256"] != meta["data"]["split_sha256"]:
        raise ValueError("The train/dev split changed")
    dev = [x for x in data if x.dev][:100]
    model = PeftModel.from_pretrained(lora.load_base(args.base), args.out, local_files_only=True).eval()
    got = dev_reference(dev, score(model, answers, dev, meta["hyperparameters"]["micro_batch"]))
    if len(got) != 100 or [r["id"] for r in got] != [r["id"] for r in expected]:
        raise ValueError("First 100 dev IDs differ")
    delta = max(abs(a["score"] - b["score"]) for a, b in zip(expected, got, strict=True))
    info = dict(
        n=len(got),
        max_absolute_difference=delta,
        tolerance=1e-3,
        passed=delta <= 1e-3,
        platform=platform.platform(),
        versions=versions(),
        kernels={} if args.recipe == "v4" else kernel_info(),
        scores=got,
    )
    result = args.out / "results" / f"dev-consistency-{platform.system()}-{time.time_ns()}.json"
    save(result, info)
    print(result, "maximum absolute difference", delta)
    return info["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("keep", "judge", "mixed"), required=True)
    parser.add_argument("--recipe", choices=("v1", "v2", "v3", "v4"), required=True)
    parser.add_argument("--parity-report", type=Path, help="Section 5.2 report, required before training v4.")
    parser.add_argument(
        "--data-round", choices=("20261209", "20261209-keep-only"),
        help="Use both December 9 supplements, or only the keep supplement for the recall ablation.",
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recall-race", type=Path, default=ROOT.parent / "hermes-optimization/memory/recall-race")
    parser.add_argument("--revision", help="Exact base commit; otherwise read the local HF download metadata.")
    # One-variable recipe comparisons (TRAINING.md 2.7): change only the LoRA scope, keep the loss and schedule.
    parser.add_argument("--targets", choices=("all-linear", "qv"), help="Override the recipe's LoRA scope.")
    parser.add_argument("--micro-batch", type=int, choices=(8, 16), default=16)
    parser.add_argument("--writer-arm", choices=("D", "G", "Q", "GQ", "DGQ", "R8"), help="Frozen reminder data arm.")
    parser.add_argument("--verify", action="store_true", help="Rescore this run's first 100 dev examples.")
    parser.add_argument("--task-v2", type=Path, help="Sealed task pair directory, v4 judge only.")
    parser.add_argument("--history-review", action="store_true", help="Apply the frozen 20261214 training pair decisions.")
    parser.add_argument("--init", choices=("fresh", "resume"), default="fresh",
                        help="For task-v2 only. Resume initializes a new run from recall-lora.")
    parser.add_argument("--check-data", action="store_true", help="Only tokenize task-v2 and audit replay on CPU.")
    args = parser.parse_args()
    if args.task_v2:
        if (args.recipe, args.task) != ("v4", "judge") or args.writer_arm or args.data_round:
            parser.error("--task-v2 requires v4 judge without a writer arm or another data round")
        args.task_v2 = args.task_v2.resolve()
    elif args.init == "resume" or args.check_data or args.history_review:
        parser.error("--init resume, --check-data and --history-review require --task-v2")
    if args.writer_arm:
        if (args.recipe, args.task) != (("v3", "mixed") if args.writer_arm == "R8" else ("v4", "keep")):
            parser.error("R8 uses v3 mixed; all other writer arms use v4 keep")
        if args.data_round not in (None, "20261209-keep-only") or args.targets not in (None, "qv"):
            parser.error("Writer comparison uses mixed-2 reminder data and q/v LoRA")
        args.data_round = "20261209-keep-only"
    if args.recipe == "v4":
        from v4_data import check_base, check_parity, FILTERED_ROUND, REVISION
        if args.task == "mixed" or args.targets == "all-linear" or args.data_round not in (None, "20261209-keep-only"):
            parser.error("v4 uses separate q/v adapters and only the keep supplement")
        args.data_round = FILTERED_ROUND if args.task == "judge" else "20261209-keep-only"
        check_base(args.base)
        if args.revision and args.revision != REVISION:
            parser.error("Wrong v4 revision")
        args.revision = REVISION
        if args.task_v2 and not args.verify and not args.parity_report:
            args.parity_report = args.task_v2.parent / "parity.json"
        if not args.verify:
            if not args.parity_report:
                parser.error("v4 training requires --parity-report")
            args.parity_record = check_parity(args.parity_report)
    elif args.data_round and args.recipe != "v3":
        parser.error("--data-round requires the v3 recipe")
    args.base = args.base.resolve()
    if args.check_data:
        if args.verify:
            parser.error("--check-data and --verify cannot be combined")
        _, source = task_data(lora.Answers(args.base, "v4"), args.recall_race, args.task_v2, args.init, args.history_review)
        print(json.dumps({k: source[k] for k in ("counts", "truncated", "encoded_rows_sha256", "task_v2")}, indent=2))
        return
    if not args.revision:
        metadata_file = args.base / ".cache/huggingface/download/config.json.metadata"
        args.revision = metadata_file.read_text().splitlines()[0] if metadata_file.is_file() else args.base.name
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("Pass the 40-character base revision with --revision")
    if args.verify:
        sys.exit(0 if verify(args) else 1)
    if args.writer_arm:
        args.writer_intake = writer_intake(args.writer_arm)
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "results").mkdir()
    # Capture Python/extension diagnostics as well as stdout in the run's own log.
    with (args.out / "train.log").open("w", encoding="utf-8", buffering=1) as log:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        with redirect_stdout(log):
            run(args)


if __name__ == "__main__":
    main()
