#!/usr/bin/env bash
# The environment of training/runs/group-20261220/run.sh, for lines_local.py. Run inside WSL as root.
set -euo pipefail
cd "$(dirname "$0")/../../.."
home=${LEDGER_TRAINING_HOME:?the WSL folder with venv, toolkit and triton}
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0
export TRITON_CACHE_DIR=$home/triton TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib CUDA_HOME=$home/toolkit
export PATH=$home/toolkit/bin:/usr/lib/wsl/lib:$PATH LD_LIBRARY_PATH=/usr/lib/wsl/lib${LEDGER_CUDA_LIB:+:$LEDGER_CUDA_LIB}
export RERANK_TEMP=${RERANK_TEMP:?the Windows temp folder as WSL sees it}
export PYTHONPATH="$PWD/training:$PWD/src"
exec "$home/venv/bin/python" -B -X utf8 -u training/runs/hs-20261220/lines_local.py "$@"
