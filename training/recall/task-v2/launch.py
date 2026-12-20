"""From the repository root, prepare a training-only archive or run the v4 judge recipe."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "training"))
from task_recall import ENCODED as EXPECTED, RACE, REVIEWED, sealed, sha


def reviewed_bundle(path):
    """Keep every unrelated file byte-identical to the validated 20261213 package."""
    from history_review import PLAN, PLAN_SHA
    original = ROOT / "benchmarks/results/task-v2/ledger-3080-reviewed.zip"
    if sha(original.read_bytes()) != "2d9800c4436b981c7c264debb5113acc2735ea318793a2a9719a7ee41637868b":
        raise ValueError("Unexpected 20261213 archive")
    if sha(PLAN.read_bytes()) != PLAN_SHA:
        raise ValueError("Unexpected historical pair decisions")
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(original) as src, zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as dst:
        for name in src.namelist():
            if name in ("training/train.py", "training/task_recall.py", "training/recall/task-v2/launch.py",
                        "training/recall/task-v2/reviewed/rows.jsonl", "training/recall/task-v2/reviewed/audit.json"):
                dst.write(ROOT / name, name)
            else:
                dst.writestr(name, src.read(name))
        for p in (ROOT / "training/history_review.py", PLAN):
            dst.write(p, p.relative_to(ROOT).as_posix())
    print(path, sha(path.read_bytes()))


def bundle(path, race):
    paths = ["training/train.py", "training/task_recall.py", "training/keeping/lora.py",
             "training/v4_data.py", "training/v4-data.json", "benchmarks/judge.py",
             "models/recall-lora/adapter.safetensors"]
    paths.extend(str(p.relative_to(ROOT)) for p in sorted((ROOT / "src").rglob("*.py")))
    paths.extend(str((HERE / f).relative_to(ROOT)) for f in (
        "parity.json", "launch.py", "exclude.json", "review.json"))
    paths.extend(str((REVIEWED / f).relative_to(ROOT)) for f in (
        "rows.jsonl", "audit.json", "codex.jsonl", "qwen.jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name in paths:
            z.write(ROOT / name, name)
        for i in range(1, 31):
            name = f"finetune/data/lib_{i:02}.json"
            z.write(race / name, "replay/" + name)
    print(path, sha(path.read_bytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["pack", "check", "fresh", "resume"])
    parser.add_argument("--base", type=Path)
    parser.add_argument("--race", type=Path, default=ROOT / "replay" if (ROOT / "replay").is_dir() else RACE)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--history-review", action="store_true", help="Use the 20261214 history decisions.")
    args = parser.parse_args()
    sealed(REVIEWED)
    if args.step == "pack":
        archive = "ledger-3080-history-20261218.zip" if args.history_review else "ledger-3080-reviewed-20261218.zip"
        path = args.out or ROOT / "benchmarks/results/task-v2" / archive
        return reviewed_bundle(path) if args.history_review else bundle(path, args.race)
    if not args.base:
        parser.error("--base must point to the original Qwen3-Reranker-0.6B")
    if args.step != "check" and not args.out:
        parser.error("--out must point to a new run directory")
    out = args.out or ROOT / "training/runs/check-only"
    cmd = [sys.executable, str(ROOT / "training/train.py"), "--task", "judge", "--recipe", "v4",
           "--base", str(args.base), "--recall-race", str(args.race), "--task-v2", str(REVIEWED),
           "--out", str(out), "--init", "resume" if args.step == "resume" else "fresh"]
    expected = EXPECTED
    if args.history_review:
        from history_review import AFTER
        cmd.append("--history-review")
        expected = AFTER
    check = json.loads(subprocess.check_output(cmd + ["--check-data"], text=True))
    if check["encoded_rows_sha256"] != expected or check["truncated"]["judge"]:
        raise ValueError("encoded examples differ from the verified split")
    print(json.dumps(check, indent=2), flush=True)
    if args.step == "check":
        return
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with bf16 required")
    print(torch.cuda.get_device_name(), flush=True)
    subprocess.run(cmd, check=True)
    subprocess.run(cmd + ["--verify"], check=True)


if __name__ == "__main__":
    main()
