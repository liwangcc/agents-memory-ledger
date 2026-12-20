#!/usr/bin/env bash
set -euo pipefail
cd /mnt/c/aiprojects/agents-memory-ledger
home=/root/ledger-training-20261208
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR=$home/triton TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib CUDA_HOME=$home/toolkit
export PATH=$home/toolkit/bin:$PATH LD_LIBRARY_PATH=/usr/lib/wsl/lib:/root/daily-test/sidecar-venv/lib/python3.11/site-packages/nvidia/cu13/lib
py=$home/venv/bin/python
export CUDA_VISIBLE_DEVICES=0
case "$1" in
    dev) shift; exec "$py" -u -X utf8 training/score_20261218.py dev "$@" ;;
    evaluate) shift; exec "$py" -u -X utf8 training/evaluate_20261218.py "$@" ;;
    *) echo 'expected dev or evaluate' >&2; exit 2 ;;
esac
