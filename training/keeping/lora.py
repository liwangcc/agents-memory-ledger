"""Load or time the local Qwen yes/no student, without calling the service."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parents[1] / "src/agents_memory_ledger/engine/semantic"))
from reranker_prompt import keep_prefix, sidecar_literals

SEED = 0
BATCH = 16
EPOCHS = 3
RATE = 2e-4
MAX_TOKENS = 256
BARS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
QUESTION = ("Does this message from a user to their assistant state something the user will want known in later "
            "sessions: a preference or a rule of theirs, a decision, a correction, a fact about themselves, their "
            "people or their projects, or something they put off for later? A question, a task for this turn only, "
            "and an instruction about this one reply do not.")
PREFIX = f"{QUESTION}\nAnswer with yes or no.\nMessage:\n"
SUFFIX = "\nAnswer:\n"


def split_data():
    rows = [json.loads(line) for line in (HERE / "sentences.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    keys = (str(row["pair"] if row.get("pair") is not None else row["text"]) for row in rows)
    aside = np.array([int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16) % 10 == 0 for key in keys])
    order = np.random.default_rng(SEED).permutation(np.flatnonzero(~aside))
    return rows, order, np.flatnonzero(aside)


class Answers:
    def __init__(self, base: Path, recipe="v1"):
        self.recipe = recipe
        self.prefix, self.suffix = PREFIX, SUFFIX
        if recipe == "v4":
            head, _, self.suffix = sidecar_literals()
            self.prefix = keep_prefix(head)
        self.tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=False, local_files_only=True,
                                                       padding_side="left")
        self.ids = []
        boundary = self.prefix + "Example." + self.suffix
        boundary_ids = self.tokenizer.encode(boundary, add_special_tokens=False)
        for answer in ("no", "yes"):
            alone = self.tokenizer.encode(answer, add_special_tokens=False)
            joined = self.tokenizer.encode(boundary + answer, add_special_tokens=False)
            if len(alone) != 1 or joined != boundary_ids + alone:
                raise ValueError(f"{answer!r} is not one token after the answer prompt")
            self.ids.append(alone[0])
        if self.ids[0] == self.ids[1]:
            raise ValueError("yes and no must have different token IDs")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.suffix_ids = self.tokenizer.encode(self.suffix, add_special_tokens=False)

    def encode(self, texts: list[str]) -> list[list[int]]:
        prompts = [self.prefix + text + self.suffix for text in texts]
        encoded = self.tokenizer(prompts, add_special_tokens=False, verbose=False)["input_ids"]
        for index, ids in enumerate(encoded):
            if len(ids) >= MAX_TOKENS:
                head = self.tokenizer.encode(self.prefix + texts[index], add_special_tokens=False)
                encoded[index] = head[:MAX_TOKENS - 1 - len(self.suffix_ids)] + self.suffix_ids
        return encoded

    def batch(self, encoded: list[list[int]], device: torch.device):
        width = max(map(len, encoded))
        pad = self.tokenizer.pad_token_id
        ids = [[pad] * (width - len(one)) + one for one in encoded]
        masks = [[0] * (width - len(one)) + [1] * len(one) for one in encoded]
        return {"input_ids": torch.tensor(ids, device=device), "attention_mask": torch.tensor(masks, device=device)}


def load_base(base: Path):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This run requires a CUDA GPU with bf16 support.")
    model, info = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.bfloat16, device_map={"": "cuda"}, use_safetensors=True,
        trust_remote_code=False, local_files_only=True, use_kernels=False, output_loading_info=True,
    )
    if info.get("missing_keys") or info.get("mismatched_keys"):
        raise RuntimeError(f"Incomplete base checkpoint: {info}")
    return model


def last_logits(model, answers: Answers, encoded: list[list[int]]):
    batch = answers.batch(encoded, model.device)
    return model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()


@torch.inference_mode()
def probabilities(model, answers: Answers, encoded: list[list[int]]) -> list[float]:
    values = last_logits(model, answers, encoded)[:, answers.ids]
    return values.softmax(dim=-1)[:, 1].tolist()


def adapter_answers(base: Path, adapter: Path):
    path = adapter / "manifest.json"
    meta = json.loads(path.read_bytes()) if path.is_file() else {}
    answers = Answers(base, meta.get("recipe"))
    if meta.get("prompt_sha256", {}).get("keep"):
        template = answers.prefix + "{text}" + answers.suffix
        if hashlib.sha256(template.encode()).hexdigest() != meta["prompt_sha256"]["keep"]:
            raise ValueError("Reminder prompt differs from the frozen candidate")
    return answers


def load_student(base: Path, adapter: Path):
    answers = adapter_answers(base, adapter)
    model = PeftModel.from_pretrained(load_base(base), adapter, is_trainable=False, local_files_only=True).eval()

    def ask(texts: list[str]) -> list[float]:
        encoded = answers.encode(texts)
        if answers.recipe == "v4":
            return probabilities(model, answers, encoded) if encoded else []
        return [value for start in range(0, len(encoded), BATCH)
                for value in probabilities(model, answers, encoded[start:start + BATCH])]

    return ask


def measure(base: Path, adapter: Path):
    ask = load_student(base, adapter)
    rows, _, test = split_data()
    texts = [next(rows[index]["text"] for index in test if rows[index]["lang"] == lang)
             for lang in ("zh", "en", "mixed")]
    answers = Answers(base)
    print(f"GPU: {torch.cuda.get_device_name()}\nPrompt token counts: {list(map(len, answers.encode(texts)))}")
    for size in (1, 3):
        for _ in range(5):
            ask(texts[:size])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(30):
            started = time.perf_counter()
            ask(texts[:size])
            torch.cuda.synchronize()
            times.append((time.perf_counter() - started) * 1000)
        print(f"{size} sentence(s) per call: median {np.median(times):.2f} ms, mean {np.mean(times):.2f} ms "
              f"(30 calls, 5 warmups)")
        print(f"  PyTorch CUDA peak allocated {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB, "
              f"peak reserved {torch.cuda.max_memory_reserved() / 2**20:.1f} MiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--adapter", type=Path, default=HERE / "lora")
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    if args.measure:
        measure(args.base, args.adapter)
    else:
        parser.error("Train with training/train.py; pass --measure here for timing.")


if __name__ == "__main__":
    main()
