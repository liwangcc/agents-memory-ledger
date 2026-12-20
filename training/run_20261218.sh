#!/usr/bin/env bash
set -euo pipefail
cd /mnt/c/aiprojects/agents-memory-ledger
home=/root/ledger-training-20261208
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0
export TRITON_CACHE_DIR=$home/triton TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib CUDA_HOME=$home/toolkit
export PATH=$home/toolkit/bin:$PATH LD_LIBRARY_PATH=/usr/lib/wsl/lib:/root/daily-test/sidecar-venv/lib/python3.11/site-packages/nvidia/cu13/lib
py=$home/venv/bin/python
case "$1" in
  check) export CUDA_VISIBLE_DEVICES=-1; exec "$py" -X utf8 -u training/new_fit.py check ;;
  preflight) exec "$py" -X utf8 -u -c 'import sys; sys.path.insert(0,"training"); import fit_20261218 as fit; fit.prepare(sys.argv[1]); print("PREFLIGHT OK",sys.argv[1])' "$2" ;;
  probe) shift; exec "$py" -X utf8 -u training/recall_20261218.py "$@" ;;
  train|verify|ready) exec "$py" -X utf8 -u training/fit_20261218.py "$@" ;;
  *) echo 'expected check, probe, ready, train or verify' >&2; exit 2 ;;
esac
