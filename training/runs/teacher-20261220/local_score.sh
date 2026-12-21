#!/usr/bin/env bash
# The environment of training/runs/group-20261220/run.sh, for local_score.py. Run inside WSL as root.
set -euo pipefail
cd /mnt/c/aiprojects/agents-memory-ledger
home=/root/ledger-training-20261208
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0
export TRITON_CACHE_DIR=$home/triton TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib CUDA_HOME=$home/toolkit
export PATH=$home/toolkit/bin:/usr/lib/wsl/lib:$PATH LD_LIBRARY_PATH=/usr/lib/wsl/lib:/root/daily-test/sidecar-venv/lib/python3.11/site-packages/nvidia/cu13/lib
exec "$home/venv/bin/python" -B -X utf8 -u training/runs/teacher-20261220/local_score.py "$@"
