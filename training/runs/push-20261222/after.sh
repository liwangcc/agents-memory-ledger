#!/usr/bin/env bash
# Once T1 is trained: record R-A1 and R-A2 with their titles and keywords, then read every kept pair with the three adapters.
set -euo pipefail
cd "$(dirname "$0")/../../.."
here=training/runs/push-20261222
until [ -f $here/work/T1/e2/instinct.safetensors ]; do pgrep -f 'fit_push.py fit T1' > /dev/null || { echo "training stopped early"; exit 1; }; sleep 15; done
while pgrep -f 'fit_push.py fit T1' > /dev/null; do sleep 3; done
bash $here/run.sh record.py old "$1"
bash $here/run.sh read.py pairs,old,dev shipped e1=$PWD/$here/work/T1/e1/instinct.safetensors e2=$PWD/$here/work/T1/e2/instinct.safetensors
