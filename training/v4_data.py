"""CPU-only row audit against the mixed-2 trainer and its archived manifest."""

import argparse
import ast
import hashlib
import inspect
import json
import math
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MIXED = HERE / "runs/mixed-q35-0.8b-20261209-2"
RECEIPT = HERE / "v4-data.json"
FILTERED_ROUND = "20261209-minus-lib05-18"
REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
BASE_SHA = "27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b"
LEGACY_SHA = "5cbe35ca4e4d38bc4dcbdfc607f1e7b8d12d59f9b73cde74e7eef1569e12bde8"
MERGED_SHA = "6cac4d1022d65749a500a0dbabf8944581c165b59d17986c7282605c5a80d3e3"
PARITY_FIELDS = {"test": ("hit5", "wrong_full_answerable", "nontarget_full", "noise_rows"),
                 "tasks": ("targets_in_full", "confused_rows")}


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_base(base):
    files = {"model.safetensors": BASE_SHA,
             "config.json": "d479c427a9ca5295218063d4f9aca4f297ab4ac27487cca7af42c84643d51ef0",
             "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
             "tokenizer_config.json": "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0"}
    for name, expected in files.items():
        if file_sha(base / name) != expected:
            raise ValueError(f"{base / name} differs from {REVISION}")


def check_parity(path):
    p = json.loads(path.read_bytes())
    if (p["base_sha256"], p["adapter_sha256"], p["merged_sha256"]) != (BASE_SHA, LEGACY_SHA, MERGED_SHA):
        raise ValueError("Section 5.2 report uses different weights")
    for group, fields in PARITY_FIELDS.items():
        a, b = p["unmerged"][group], p["merged"][group]
        if (a["rows"], b["rows"]) != ({"test": 360, "tasks": 36}[group],) * 2 or any(a[k] != b[k] for k in fields):
            raise ValueError(f"Section 5.2 differs on {group}")
        gaps = p["logit_difference"][group]
        if gaps["pairs"] < 1 or not math.isfinite(gaps["max_abs"]):
            raise ValueError(f"Missing pairwise logits for {group}")
    if not p["passed"]:
        raise ValueError("Section 5.2 failed")
    return p


def row_hashes(rows):
    states = {"train": hashlib.sha256(), "dev": hashlib.sha256()}
    for x in rows:
        line = json.dumps([x.key, x.task, x.kind, x.target, x.ids], ensure_ascii=False, separators=(",", ":"))
        states["dev" if x.dev else "train"].update((line + "\n").encode())
    return {k: h.hexdigest() for k, h in states.items()}


def evidence(rows, source):
    return dict(counts=source["counts"], grouping=source["grouping"], split_sha256=source["split_sha256"],
                encoded_rows_sha256=row_hashes(rows), truncated=source["truncated"],
                files=[(dict(f, path=Path(f["path"]).name)) for f in source["files"]])


def verify_training_rows(task, data, source):
    r = json.loads(RECEIPT.read_bytes())
    if evidence(data, source) != r["tasks"][task]["training_inputs"]:
        raise ValueError(f"{task} training inputs differ from the mixed-2 replay")
    return {"reference_run": r["reference_run"], "compared": len(data),
            "mismatches": 0, "receipt_sha256": file_sha(RECEIPT)}


def exclude_t12(rows, source):
    # Verify the original mixed-2 inventory and split before applying the one approved change.
    audit = verify_training_rows("judge", rows, source)
    expected = {f"lib_05/18/a{i}" for i in range(1, 25)}
    excluded = [row for row in rows if row.key in expected]
    if len(excluded) != 24 or {r.key for r in excluded} != expected or any(r.dev for r in excluded):
        raise ValueError("Expected exactly the 24 training pairs from lib_05 message 19")
    kept = [row for row in rows if row.key not in expected]
    hashes = row_hashes(kept)
    if hashes["dev"] != row_hashes(rows)["dev"] or len(kept) != 23304 + 2592:
        raise ValueError("Unexpected dev or train rows after removing lib_05/18")
    source.update(
        mixed_2_audit={**audit, "retained_train": 23304, "retained_dev": 2592},
        exclusions={"reason": "The original query is identical to J-T/T12; exclude all 24 training pairs.",
                    "library": "lib_05", "message_index_zero_based": 18, "message_number": 19,
                    "pair_ids": [r.key for r in excluded]},
        counts={"train": {"judge": 23304}, "dev": {"judge": 2592}},
        split_sha256=hashlib.sha256("\n".join(f"{r.key}:{int(r.dev)}" for r in kept).encode()).hexdigest(),
        encoded_rows_sha256=hashes,
    )
    return kept, source


class TextRows:
    """Identity encoding exposes the actual text passed to each tokenizer, before truncation."""

    def __init__(self, prefix, suffix):
        self.prefix, self.suffix = prefix, suffix
        self.tokenizer = self

    def __call__(self, texts, **kwargs):
        return {"input_ids": [[t] for t in texts]}

    def encode(self, text, **kwargs):
        return [text] if isinstance(text, str) else [[t] for t in text]


def audit(base, race):
    import train

    check_base(base)
    meta = json.loads((MIXED / "manifest.json").read_bytes())
    # The manifest recorded a dirty checkout. Check the exact script blob before replay.
    script = subprocess.check_output(["git", "show", meta["git_commit"] + ":" + meta["script"]], cwd=ROOT)
    if hashlib.sha256(script).hexdigest() != meta["script_sha256"]:
        raise ValueError("Cannot reproduce the archived mixed-2 trainer")
    tree = ast.parse(script)
    functions = [f for f in tree.body if isinstance(f, ast.FunctionDef)
                 and f.name in ("judge_prompt", "keep_split", "dataset")]
    split = next(f for f in functions if f.name == "keep_split")
    if ast.dump(split) != ast.dump(ast.parse(inspect.getsource(train.keep_split)).body[0]):
        raise ValueError("Reminder grouping algorithm differs from mixed-2")
    ns = vars(train).copy()
    exec(compile(ast.Module(functions, type_ignores=[]), meta["script"], "exec"), ns)
    if train.prompt_hashes() != meta["prompt_sha256"]:
        raise ValueError("Mixed-2 reference prompts changed")
    ref, source = ns["dataset"]("mixed", TextRows(train.lora.PREFIX, train.lora.SUFFIX), race,
                                meta["recipe"], meta["data_round"])
    expected = meta["data"]
    for field in ("grouping", "counts", "split_sha256"):
        if source[field] != expected[field]:
            raise ValueError(f"Mixed-2 replay differs on {field}")
    def files(rows):
        return [dict(row, path=Path(row["path"]).name) for row in rows]
    if files(source["files"]) != files(expected["files"]):
        raise ValueError("Mixed-2 data files changed")

    answers = train.lora.Answers(base, "v4")
    report = dict(reference_run=MIXED.name, reference_script_sha256=meta["script_sha256"],
                  reference_git_commit=meta["git_commit"], mixed_split_sha256=source["split_sha256"],
                  base_revision=REVISION, prompt_sha256=train.prompt_hashes("v4"), tasks={})
    for task in ("keep", "judge"):
        reference = [r for r in ref if r.task == task]
        raw, _ = train.dataset(task, TextRows(answers.prefix, answers.suffix), race, "v4", meta["data_round"])
        for a, b in zip(reference, raw, strict=True):
            if a != b:
                raise ValueError(f"Mixed-2 row mismatch: {task} {a.key} vs {b.key}")
        encoded, inputs = train.dataset(task, answers, race, "v4", meta["data_round"])
        report["tasks"][task] = dict(compared=len(raw), mismatches=0, text_rows_sha256=row_hashes(raw),
                                     training_inputs=evidence(encoded, inputs))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--recall-race", type=Path, default=ROOT.parent / "hermes-optimization/memory/recall-race")
    parser.add_argument("--write", type=Path, help="Exclusively create a replay receipt.")
    args = parser.parse_args()
    report = audit(args.base, args.recall_race)
    if args.write:
        with args.write.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    elif report != json.loads(RECEIPT.read_bytes()):
        raise SystemExit("Audit differs from the saved receipt")
    for task, item in report["tasks"].items():
        print(task, item["training_inputs"]["counts"], "mismatches", item["mismatches"])
