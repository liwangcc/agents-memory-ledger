#!/bin/bash
set -eu
cd /mnt/d/ledger-full-1215
py="$HOME/ledger-training/remote-3080/dates-lr1/bin/python"
for depth in 4 24; do
    tag=bf16-four
    if [[ $depth == 24 ]]; then tag=bf16-full; fi
    if [[ -s $tag/two-hop.json ]]; then continue; fi
    "$py" -B -u service.py instinct-2b-bf16 "$depth" "$tag"
done
echo complete
