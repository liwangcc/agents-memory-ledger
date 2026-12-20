#!/bin/bash
set -eu
cd /mnt/d/ledger-full-1215
home="$HOME/ledger-training/remote-3080"
mkdir -p "$home/instinct-1215"
for f in "$home"/instinct-two-20261214-a/model/* ../ledger-depth-1215/tokenizer*.json; do
    ln -sfn "$(realpath "$f")" "$home/instinct-1215/$(basename "$f")"
done
"$home/dates-lr1/bin/python" -m zipfile -e service.zip .
if ! test -d src/snowballstemmer; then cp -r /mnt/d/ledger-dates-1214-lr1/snowballstemmer src/; fi
PYTHONPATH="src:$home/instinct-two-20261214-a/deps" "$home/dates-lr1/bin/python" -B -c 'from agents_memory_ledger import client,sidecar,config; import transformers,sentence_transformers;print(transformers.__version__,sentence_transformers.__version__)'
sha256sum "$home"/instinct-1215/{config,tokenizer,tokenizer_config}.json
