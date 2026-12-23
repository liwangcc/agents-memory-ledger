#!/usr/bin/env bash
# On the 3080, in $REMIND_HOME/remind-20261223: bash run.sh probe | bash run.sh run (starts again where it stopped)
set -euo pipefail
H=${REMIND_HOME:?the folder with venv, models, cache and tmp}; cd "$H/remind-20261223"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR=$H/cache/triton TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib LD_LIBRARY_PATH=/usr/lib/wsl/lib TMPDIR=$H/tmp
base=$H/models/instinct-2b-37e8252
case "$1" in probe) set -- probe data.json "$base" ;; run) set -- run data.json "$base" out ;; *) exit 2 ;; esac
exec "$H/venv/bin/python" -B -u -X utf8 fit_remind.py "$@"
