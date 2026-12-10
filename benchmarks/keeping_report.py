"""Machine-readable companion to decide.py lora. Each latency observation is one complete message."""

import argparse
from datetime import datetime
import hashlib
import inspect
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training/keeping"))
import lora
from agents_memory_ledger import keeping

NAMES = {"keeping-holdout.txt": "K-T1", "keeping-holdout-2026-12-07.txt": "K-T2", "keeping-statements.txt": "K-T3"}


def cpu_student(base, adapter):
    from transformers import AutoModelForCausalLM
    from peft import PeftModel

    # WSL has CUDA-only training kernels installed. Use the model's reference implementations on CPU.
    if json.loads((base / "config.json").read_bytes())["model_type"].startswith("qwen3_5"):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
        for name in ("causal_conv1d_fn", "torch_chunk_gated_delta_rule"):
            if hasattr(qwen, name):
                setattr(qwen, name, inspect.unwrap(getattr(qwen, name)))
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.float32, local_files_only=True, trust_remote_code=False, use_kernels=False
    )
    model = PeftModel.from_pretrained(model, adapter, local_files_only=True).eval()
    answers = lora.adapter_answers(base, adapter)

    def ask(texts):
        return lora.probabilities(model, answers, answers.encode(texts))

    return ask


def run(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--warmup-file", type=Path, help="Use a separate message file for timing warmup.")
    args = parser.parse_args(argv)
    gpu = args.device == "cuda"
    ask = lora.load_student(args.base, args.adapter) if gpu else cpu_student(args.base, args.adapter)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    for source in args.files:
        groups = keeping.messages(source.read_text(encoding="utf-8"))
        inputs = [
            (label, i + 1, msg, keeping.pieces(msg))
            for label, rows in zip(("keep", "plain"), groups)
            for i, msg in enumerate(rows)
        ]
        # Triton specializes on shape; cover the multi-sentence batches before timing steady-state CUDA.
        if args.warmup_file:
            groups_for_warmup = keeping.messages(args.warmup_file.read_text(encoding="utf-8"))
            warmup = [keeping.pieces(msg) for group in groups_for_warmup for msg in group]
        else:
            warmup = [pieces for _, _, _, pieces in (inputs if gpu else inputs[:5])]
        for pieces in warmup:
            if pieces:
                ask(pieces)
        if gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        rows = []
        for label, i, msg, pieces in inputs:
            start = time.perf_counter()
            probs = ask(pieces) if pieces else [0.0]
            if gpu:
                torch.cuda.synchronize()
            elapsed = 1000 * (time.perf_counter() - start)
            rows.append(
                dict(
                    id=f"{label}/{i}",
                    label=label,
                    zh=bool(keeping._CJK.search(msg)),
                    p=max(probs),
                    ms=elapsed,
                    pieces=len(pieces),
                    message=msg,
                    deciding_sentence=pieces[int(np.argmax(probs))] if pieces else "",
                )
            )
        thresholds = []
        for bar in lora.BARS:

            def counts(label, zh=False):
                sub = [r for r in rows if r["label"] == label and (not zh or r["zh"])]
                return [sum(r["p"] >= bar for r in sub), len(sub)]

            thresholds.append(
                dict(
                    threshold=bar,
                    hits=counts("keep"),
                    false_positives=counts("plain"),
                    zh_hits=counts("keep", True),
                    zh_false_positives=counts("plain", True),
                )
            )
        errors = [r for r in rows if (r["p"] >= 0.5) != (r["label"] == "keep")]
        times = [r["ms"] for r in rows]
        name = NAMES.get(source.name, source.stem)
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        reference_path = Path(__file__).with_name("keeping-references.json")
        reference = json.loads(reference_path.read_text(encoding="utf-8"))["sets"].get(name)
        if reference and reference["source_sha256"] != source_hash:
            reference = None
        manifest = args.adapter / "manifest.json"
        if reference and manifest.is_file() and json.loads(manifest.read_bytes()).get("recipe") == "v4":
            mixed = ROOT / "training/runs/mixed-q35-0.8b-20261209-2"
            records = sorted((mixed / "results").glob(f"{name}-20261209-*-{args.device}.json"))
            baseline = json.loads(records[0].read_bytes())
            if baseline["sha256"] != source_hash:
                raise ValueError("Mixed-2 regression source changed")
            threshold = next(row for row in baseline["thresholds"] if row["threshold"] == 0.5)
            reference.pop("previous_student_at_0.5", None)
            reference["mixed_2_at_0.5"] = {"archive": records[0].relative_to(ROOT).as_posix(), **threshold}
        result = dict(
            test=name,
            run=args.adapter.name,
            source=source.name,
            sha256=source_hash,
            references=reference,
            device=args.device,
            platform=platform.platform(),
            torch=torch.__version__,
            dtype="bf16" if gpu else "fp32",
            cpu_threads=None if gpu else 4,
            thresholds=thresholds,
            errors_at_half=errors,
            latency=dict(
                unit="ms/message",
                warmups=len(warmup),
                warmup_source=(args.warmup_file or source).name,
                n=len(times),
                p50=float(np.percentile(times, 50)),
                p95=float(np.percentile(times, 95)),
            ),
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if gpu else 0.0,
            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20 if gpu else 0.0,
        )
        path = args.report_dir / f"{name}-{datetime.now():%Y%m%d-%H%M%S}-{args.device}.json"
        with path.open("x", encoding="utf-8") as out:
            json.dump(result, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write("\n")
        print(name, args.device, thresholds[2], result["latency"], path, flush=True)
