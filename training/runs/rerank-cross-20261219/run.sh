#!/usr/bin/env bash
# The offline WSL environment of training/evaluate_20261218.sh. Inference and analysis only, never training.
set -euo pipefail
cd /mnt/c/aiprojects/agents-memory-ledger
home=/root/ledger-training-20261208
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TRITON_CACHE_DIR=$home/triton TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib CUDA_HOME=$home/toolkit
export PATH=$home/toolkit/bin:$PATH LD_LIBRARY_PATH=/usr/lib/wsl/lib:/root/daily-test/sidecar-venv/lib/python3.11/site-packages/nvidia/cu13/lib
export CUDA_VISIBLE_DEVICES=0 RERANK_TEMP=${RERANK_TEMP:-/mnt/c/Users/52827/AppData/Local/Temp}
exec "$home/venv/bin/python" -u -X utf8 "training/runs/rerank-cross-20261219/$1.py" "${@:2}"
