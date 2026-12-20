#!/bin/bash
# Start after train24.py. Evaluate only the development packet and the previously used 398 questions.
set -eu
cd /mnt/d/ledger-full-1215
test "$(tail -1 fit.log)" = finished
for epoch in 2 1 3; do
    for bits in 16 8; do
        bash run.sh 2b evaluate "$bits" "$epoch"
    done
done
echo complete
