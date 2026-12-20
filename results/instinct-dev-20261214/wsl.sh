#!/bin/bash
set -eu
home=$HOME/ledger-training-20261208
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TRITON_CACHE_DIR="$home/triton" TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib
export PATH="$home/toolkit/bin:$PATH" CUDA_HOME="$home/toolkit"
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:/root/daily-test/sidecar-venv/lib/python3.11/site-packages/nvidia/cu13/lib
exec "$home/venv/bin/python" -B -u -X utf8 "$(dirname "$0")/score.py" "$@"
