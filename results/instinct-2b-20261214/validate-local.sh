#!/bin/bash
set -eu
home=$HOME/ledger-training-20261208
export TRITON_CACHE_DIR="$home/triton" TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib
export PATH="$home/toolkit/bin:$PATH" CUDA_HOME="$home/toolkit"
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:/root/daily-test/sidecar-venv/lib/python3.11/site-packages/nvidia/cu13/lib
cd "$(dirname "$0")"
cache=/mnt/c/Users/52827/AppData/Local/ledger-eval
exec "$home/venv/bin/python" -B -u validate.py "$cache/instinct-2b-37e8252" "$cache/compare-2b-20261214/dev.json" pilot "full-4060-$1.json" "$1"
