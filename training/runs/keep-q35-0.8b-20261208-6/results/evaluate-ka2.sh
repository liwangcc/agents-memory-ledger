#!/usr/bin/env bash
# Claude runs this in WSL Ubuntu as root, once per frozen keep-capable candidate.
set -euo pipefail
if [[ $# != 2 ]]; then
  echo "Usage: bash $0 {keep|mixed} /path/to/acceptance.txt" >&2
  exit 2
fi
input=$(realpath -e -- "$2")
[[ -f "$input" && -r "$input" ]]
cd ../agents-memory-ledger
case "$1" in
  keep) run=training/runs/keep-q35-0.8b-20261208-6 ;;
  mixed) run=training/runs/mixed-q35-0.8b-20261208-1 ;;
  *) echo "Use keep or mixed" >&2; exit 2 ;;
esac
work=~/ledger-training-20261208
py="$work/venv/bin/python"
base=~/AppData/Local/Temp/ledger-decision-20261208-92141d48/models/Qwen3.5-0.8B-Base
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TRITON_CACHE_DIR="$work/triton" TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib CUDA_HOME="$work/toolkit"
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH=/usr/lib/wsl/lib:~/daily-test/sidecar-venv/lib/python3.11/site-packages/nvidia/cu13/lib
[[ -x "$py" && -f "$base/config.json" && -f "$run/adapter_model.safetensors" ]]
if compgen -G "$run/results/K-A2-*.json" >/dev/null; then
  echo "A K-A2 report already exists for $run" >&2
  exit 1
fi
# The scoring CLI uses the input basename for its report. The blind set stays with Claude.
stage=$(mktemp -d)
trap 'rm -f -- "$stage/K-A2.txt"; rmdir -- "$stage"' EXIT
ln -s -- "$input" "$stage/K-A2.txt"
# Exclusive creation protects against a duplicate or concurrent invocation.
( set -o noclobber; date -u +%FT%TZ > "$run/results/K-A2.started" )
"$py" -u benchmarks/decide.py lora "$base" "$run" "$stage/K-A2.txt" \
  --warmup-file benchmarks/keeping-holdout.txt --device cuda --report-dir "$run/results"
