#!/usr/bin/env bash
# score_kept.py ask on this machine's 4060, inside WSL as root: score_local.sh <pack.json> <adapter>...
set -euo pipefail
cd "$(dirname "$0")/../../.."
source <(grep '^export\|^home=' training/runs/teacher-20261220/local_score.sh)
pack=$1; shift
exec "$home/venv/bin/python" -B -X utf8 -u training/runs/remind-20261223/score_kept.py ask "$pack" "${AML_BENCH_INSTINCT:?the Instinct 2B base}" src/agents_memory_ledger/engine/semantic "$@"
