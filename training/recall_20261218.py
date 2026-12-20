"""Frozen data and one backward pass for the two December 18 recall candidates."""

import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import platform
import subprocess
import time

import new_fit
import train as t
from scenario_keywords import ROOT, load, require, save
from train import torch
from v4_data import BASE_SHA, REVISION, file_sha, row_hashes


RUNS = ROOT / "training/runs"
DEVICE = "NVIDIA GeForce RTX 4060 Laptop GPU"
REGISTER_SHA = "b89fcd8a93e7f55e2f5696abd11c783d7636e02ba2651b728caa5297228d024a"
BASE_2B = Path("/mnt/c/Users/52827/AppData/Local/ledger-eval/instinct-2b-37e8252")
SPECS = {
    "0.6b": dict(repo="Qwen/Qwen3-Reranker-0.6B", revision=REVISION, sha256=BASE_SHA,
                 targets=["q_proj", "v_proj"], layers=28, params=2293760, words=[2152, 9693]),
    "2b": dict(repo="srpone/zoowork-instinct-reranker-2b", revision="37e8252adbae8b5c3cf41d8195a031f5d2da0398",
               sha256="9d1a9edc371dd1dd1b067c1302c99122b70132cb1e7d7db029047508c8028a26",
               targets=["gate_proj", "up_proj", "down_proj"], layers=24, params=9437184, words=[2083, 9405]),
}
MIB = 2**20


def check_instinct():
    import instinct

    require(not (BASE_2B / "model.safetensors").exists(), "ambiguous Instinct checkpoint")
    for name, digest in instinct._FILES.items():
        if name.endswith(".safetensors"):
            require(digest == SPECS["2b"]["sha256"], "wrong Instinct revision")
        require(file_sha(BASE_2B / name) == digest, f"Instinct checksum mismatch: {name}")


def retokenize(answers, rows):
    """Recover every sealed strict prompt losslessly before changing vocabularies."""
    new = t.lora.Answers(BASE_2B, "v4")
    result = []
    for start in range(0, len(rows), 512):
        batch = rows[start:start + 512]
        original = [r.ids for r in batch]
        prompts = answers.tokenizer.batch_decode(original, skip_special_tokens=False,
                                                  clean_up_tokenization_spaces=False)
        require(all(p.startswith(t.HEAD) and p.endswith(t.TAIL) for p in prompts), "prompt boundary drift")
        options = dict(add_special_tokens=False, truncation=False, verbose=False)
        require(answers.tokenizer(prompts, **options)["input_ids"] == original, "lossy prompt decoding")
        tokens = new.tokenizer(prompts, **options)["input_ids"]
        require(new.tokenizer.batch_decode(tokens, skip_special_tokens=False,
                                           clean_up_tokenization_spaces=False) == prompts, "lossy 2B encoding")
        result.extend(replace(r, ids=ids) for r, ids in zip(batch, tokens, strict=True))
    return new, result


def inputs(size):
    require(file_sha(new_fit.REGISTER) == REGISTER_SHA, "changed December 18 register")
    lock = new_fit.new.prior()
    b2 = new_fit.b2.B2 / "sealed"
    require(file_sha(b2 / "manifest.json") == lock["inputs"]["registration"]["seal"], "changed B2 seal")
    for name, digest in load(b2 / "manifest.json")["files"].items():
        require(file_sha(b2 / name) == digest, f"changed B2 file: {name}")
    require(not (new_fit.BASE / "adapter_config.json").exists(), "expected a raw Qwen base")
    answers, rows, info, plans = new_fit.checked(new_fit.BASE)
    require(info["counts"] == {"train": 30434, "dev": 3339} and len({r.key for r in rows}) == 33773,
            "wrong coverage")
    require([len(p) for p in plans] == [1904] * 3, "unexpected schedule")
    flips = Counter("dev" if r.dev else "train" for r in rows if r.key.startswith("task-v2/")
                    and r.kind == "generic" and r.key.endswith("/no") and r.target == 1)
    require(flips == {"train": 148, "dev": 20}, "generic no_label correction missing")
    if size == "2b":
        require(not (BASE_2B / "adapter_config.json").exists(), "expected a raw Instinct base")
        check_instinct()
        answers, rows = retokenize(answers, rows)
        require(row_hashes(rows) == {
            "train": "f4ec5bce2d446f6d9c8d160adf4e1f6735df6e978fa5abcc361d4fd0e939bb57",
            "dev": "6c347311a083d223db1bfa7cab88309b00d0c78f0a2abbafb3a714b5bde4f994",
        }, "2B encoding drift")
    require(answers.ids == SPECS[size]["words"], "wrong no/yes IDs")
    lengths = {s: max(len(r.ids) for r in rows if r.dev == flag) for s, flag in (("train", False), ("dev", True))}
    require(max(lengths.values()) <= 512, "input longer than 512 tokens")
    probe = sorted((i for i, r in enumerate(rows) if not r.dev), key=lambda i: -len(rows[i].ids))[:16]
    data = dict(register_sha256=REGISTER_SHA, sealed_qwen=info, generic_no_to_yes=dict(flips),
                encoded_rows_sha256=row_hashes(rows), max_tokens=lengths, truncated=0,
                probe=[dict(key=rows[i].key, tokens=len(rows[i].ids)) for i in probe])
    print(size, info["counts"], "generic", flips, "max tokens", lengths, "longest 16",
          [len(rows[i].ids) for i in probe], data["encoded_rows_sha256"], flush=True)
    return answers, rows, plans, probe, data


def environment(size):
    lock = new_fit.new.prior()
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == DEVICE
            and torch.cuda.is_bf16_supported(), "expected the local BF16 4060 Laptop")
    require(t.versions() == lock["trainer_versions"], "wrong B2 environment")
    packages = ("triton", "tokenizers", "accelerate", "numpy", "safetensors")
    kernels = t.kernel_info() if size == "2b" else {}
    return dict(gpu=DEVICE, python=platform.python_version(), versions=t.versions() | {p: version(p) for p in packages},
                torch_build=str(torch.__version__), cuda=torch.version.cuda, kernels=kernels,
                total_mib=torch.cuda.get_device_properties(0).total_memory / MIB)


def recipe(size):
    require((t.SEED, t.BATCH, t.EPOCHS, t.RATE) == (0, 16, 3, 2e-4), "training defaults changed")
    return dict(init="fresh", seed=0, epochs=3, steps=5712, optimizer="AdamW", lr=t.RATE, weight_decay=0,
                schedule="constant", warmup=0, micro_batch=16, grad_accum=1, max_tokens=512, precision="bf16",
                loss="full_vocabulary_CE", logits_to_keep=1, readings=["strict"], gradient_checkpointing=True,
                rank=16, alpha=16, dropout=0, target_modules=SPECS[size]["targets"])


def base(size):
    return new_fit.BASE if size == "0.6b" else BASE_2B


def fresh(size):
    spec = SPECS[size]
    t.set_seed(0)
    net = t.lora.load_base(base(size))
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = t.LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=16, lora_dropout=0,
                       target_modules=spec["targets"])
    net = t.get_peft_model(net, cfg).train()
    layers = t.check_layers(net, True, spec["layers"])
    require(layers == [len(spec["targets"])] * spec["layers"], "wrong layer coverage")
    require(net.is_gradient_checkpointing and all(p.is_cuda for p in net.parameters()), "unexpected placement")
    params = {n: p for n, p in net.named_parameters() if p.requires_grad}
    require(sum(p.numel() for p in params.values()) == spec["params"]
            and len(params) == 2 * sum(layers) and all(p.dtype == torch.float32 for p in params.values()),
            "unexpected trainable parameters")
    return net, params


def backward(net, answers, rows, batch):
    require(0 < len(batch) <= 16 and not any(rows[i].dev for i in batch), "invalid training batch")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = t.lora.last_logits(net, answers, [rows[i].ids for i in batch])
        y = torch.tensor([answers.ids[rows[i].target] for i in batch], device=net.device)
        loss = torch.nn.functional.cross_entropy(logits, y, reduction="sum") / len(batch)
    loss.backward()
    return loss.detach()


def check_gradients(params, size):
    require(all(p.grad is not None for p in params.values()), "missing LoRA gradient")
    norms = torch.stack([p.grad.detach().norm() for p in params.values()])
    require(torch.isfinite(norms).all().item(), "nonfinite gradient")
    b = [v for n, v in zip(params, norms.tolist(), strict=True) if ".lora_B." in n]
    require(len(b) == len(SPECS[size]["targets"]) * SPECS[size]["layers"] and min(b) > 0, "zero B gradient")
    return dict(finite=len(params), nonzero_B=len(b), min_B_norm=min(b), max_B_norm=max(b))


def free_mib():
    raw = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.free",
                                   "--format=csv,noheader,nounits"], text=True)
    return int(raw.strip())


def signature(size, data, env):
    return dict(size=size, model=SPECS[size], data=data, environment=env, hyperparameters=recipe(size),
                prompt_sha256=t.prompt_hashes("v4"), runner_sha256=file_sha(Path(__file__)))


def preflight(size, out):
    require(not out.exists(), f"receipt already exists: {out}")
    start = time.monotonic()
    answers, rows, _, probe, data = inputs(size)
    env = environment(size)
    result = signature(size, data, env)
    result.update(utc=datetime.now(timezone.utc).isoformat(), optimizer_steps=0, checkpoints=0,
                  initial_free_mib=free_mib(), status="failed", stage="load")
    print("Free dedicated MiB before loading", result["initial_free_mib"], flush=True)
    torch.cuda.reset_peak_memory_stats()
    try:
        net, params = fresh(size)
        torch.cuda.synchronize()
        result.update(stage="forward_backward", loaded_mib=torch.cuda.memory_allocated() / MIB)
        tick = time.monotonic()
        loss = backward(net, answers, rows, probe)
        torch.cuda.synchronize()
        result["backward_including_forward_seconds"] = time.monotonic() - tick
        require(torch.isfinite(loss).item(), "nonfinite loss")
        result.update(stage="check", loss=loss.item(), gradients=check_gradients(params, size))
        result.update(free_after_backward_mib=free_mib(), adam_moments_estimate_mib=8 * SPECS[size]["params"] / MIB,
                      status="passed", stage="done")
    except torch.OutOfMemoryError as exc:
        result.update(status="oom", error=str(exc))
        raise
    finally:
        result.update(peak_allocated_mib=torch.cuda.max_memory_allocated() / MIB,
                      peak_reserved_mib=torch.cuda.max_memory_reserved() / MIB,
                      elapsed_seconds=time.monotonic() - start)
        save(out, result)
        print(result["status"], size, result["stage"], "allocated", result["peak_allocated_mib"],
              "reserved", result["peak_reserved_mib"], "MiB", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=SPECS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    preflight(args.size, args.out)
