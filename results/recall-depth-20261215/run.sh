#!/bin/bash
set -eu
name="$1"
op="$2"
shift 2
here=$(dirname "$(realpath "$0")")
if [[ "$name" = "2b" ]]; then
    home="$HOME/ledger-training/remote-3080"
    export PYTHONPATH="$home/instinct-two-20261214-a/deps"
    py="$home/py312/bin/python"
    base="$home/instinct-two-20261214-a/model"
    data=/mnt/d/ledger-instinct08-1214-a
else
    home="$HOME/ledger-training-20261208"
    export TRITON_CACHE_DIR="$home/triton" TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib
    export PATH="$home/toolkit/bin:$PATH" CUDA_HOME="$home/toolkit"
    export LD_LIBRARY_PATH=/usr/lib/wsl/lib:/root/daily-test/sidecar-venv/lib/python3.11/site-packages/nvidia/cu13/lib
    py="$home/venv/bin/python"
    assets=/mnt/c/Users/52827/AppData/Local/ledger-eval
    base="$assets/instinct-0.8b-ca19763"
    data="$assets/compare-2b-20261214"
    if [[ "$name" = "06" ]]; then
        base=/mnt/c/aiprojects/hermes-optimization/vendor/models/qwen3-reranker-0.6b
        data="$assets/depth-06-20261215"
    fi
fi
cache="$home/depth-20261215/$name"
exec "$py" -B -u "$here/$op.py" "$name" "$base" "$data" "$cache" "$@"
