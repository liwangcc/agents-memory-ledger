#!/usr/bin/env bash
# WSL Ubuntu: one scored pass per acceptance set and frozen reminder candidate.
set -euo pipefail
if [[ $# != 3 || ( ! $1 =~ ^K-A[1-9][0-9]*$ && $1 != K-T1 ) ]]; then
  echo "Usage: bash $0 K-A<number>|K-T1 RUN_DIRECTORY INPUT_FILE" >&2
  exit 2
fi
suite=$1
run=$(realpath -e -- "$2")
input=$(realpath -e -- "$3")
results="$run/results"
[[ -d "$results" && -f "$input" && -r "$input" ]]
if [[ $suite == K-T1 ]]; then
  public=$(realpath -e -- "$(dirname -- "${BASH_SOURCE[0]}")/keeping-holdout.txt")
  [[ "$input" -ef "$public" ]]
  results="$results/public-entry"
  mkdir -p -- "$results"
fi
shopt -s nullglob
reports=("$results/$suite"-*.json)
if (( ${#reports[@]} )) || [[ -e "$results/$suite.started" ]]; then
  echo "$suite already started or reported for $run" >&2
  exit 1
fi

cd -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")/.."
work=${LEDGER_TRAINING_WORK:-"$HOME/ledger-training-20261208"}
py=${LEDGER_TRAINING_PYTHON:-"$work/venv/bin/python"}
repo=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["base"]["repo"])' "$run/manifest.json")
case "$repo" in
  Qwen/Qwen3-Reranker-0.6B)
    base=${LEDGER_TRAINING_BASE:-"$work/models/qwen3-reranker-0.6b"} ;;
  Qwen/Qwen3.5-0.8B-Base)
    base=${LEDGER_TRAINING_BASE:-"$work/models/Qwen3.5-0.8B-Base"} ;;
  *) echo "Unknown candidate base: $repo" >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TRITON_CACHE_DIR="$work/triton" TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib CUDA_HOME="$work/toolkit"
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$py" - "$base" "$run" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

base, run = map(Path, sys.argv[1:])
meta = json.loads((run / "manifest.json").read_bytes())
if meta.get("status") != "complete" or meta["task"] not in {"keep", "mixed"}:
    sys.exit("Expected a frozen keep or mixed adapter")
revision = base / ".cache/huggingface/download/config.json.metadata"
rev = revision.read_text().splitlines()[0] if revision.is_file() else base.name
sys.path.insert(0, "training")
from keeping import lora
if meta.get("recipe") == "v4":
    from v4_data import REVISION, check_base
    if meta["base"]["revision"] != REVISION:
        sys.exit("Wrong v4 base revision")
    check_base(base)
elif rev != meta["base"]["revision"] or not (base / "config.json").is_file():
    sys.exit("Base differs from the candidate manifest")
lora.adapter_answers(base, run)
if hashlib.sha256((run / "adapter_model.safetensors").read_bytes()).hexdigest() != meta["adapter_sha256"]:
    sys.exit("Adapter differs from the candidate manifest")
PY

# keeping_report derives the report name from the input basename.
stage=$(mktemp -d)
trap 'rm -f -- "$stage/$suite.txt"; rmdir -- "$stage"' EXIT
ln -s -- "$input" "$stage/$suite.txt"
# Exclusive creation also covers two invocations passing the initial check together.
if ! (set -o noclobber; date -u +%FT%TZ > "$results/$suite.started"); then
  echo "Could not reserve $suite for $run" >&2
  exit 1
fi
"$py" -u benchmarks/decide.py lora "$base" "$run" "$stage/$suite.txt" \
  --warmup-file benchmarks/keeping-holdout.txt --device cuda --report-dir "$results"
