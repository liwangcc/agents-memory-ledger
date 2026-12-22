#!/usr/bin/env bash
# The offline WSL environment of training/runs/rerank-cross-20261219/run.sh: run.sh <script> [arguments]
set -euo pipefail
cd "$(dirname "$0")/../../.."
home=${LEDGER_TRAINING_HOME:?the WSL folder with venv, toolkit and triton}
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TRITON_CACHE_DIR=$home/triton TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib CUDA_HOME=$home/toolkit
export PATH=$home/toolkit/bin:$PATH LD_LIBRARY_PATH=/usr/lib/wsl/lib${LEDGER_CUDA_LIB:+:$LEDGER_CUDA_LIB}
export CUDA_VISIBLE_DEVICES=0 RERANK_TEMP=${RERANK_TEMP:?the Windows temp folder as WSL sees it}
exec "$home/venv/bin/python" -B -u -X utf8 "training/runs/push-20261222/${1:-screen.py}" "${@:2}"
