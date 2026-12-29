#!/usr/bin/env bash
# Puts everything run.sh needs into one folder that knows nothing of where it was made: bash pack.sh <folder> <root of this run> <src with attention's projections>
# <root> holds fit/ (short.jsonl and long.jsonl, each with "base" and "was"; scale-pairs.jsonl), sets/, rec/e0/, rec/hard/, probe files and run/; recipe.txt is the recipe that did best on the small card.
set -euo pipefail; here=$(cd "$(dirname "$0")" && pwd); out=$1 root=$2 src=$3; mkdir -p "$out"/{code,data,sets,rec,fit,log,read}
cp "$here"/{run.sh,recipe.txt} "$here"/../PICK.md "$out"/; sed "s#\.\./PICK\.md#PICK.md#g" "$here"/README.md > "$out"/README.md; cp "$here"/../{fit_hard,mix_hard,pick_hard,read_pairs,rescale,base_scores,probe}.py "$here"/../../push-context-20261224/{replay,retune,pick,reread,build,record}.py "$here"/../../../recall/shortcuts.py "$out"/code/
rm -rf "$out"/code/src; cp -r "$src" "$out"/code/src; find "$out"/code -name __pycache__ -prune -exec rm -rf {} +
cat "$root"/fit/{short,long}.jsonl > "$out"/data/all.jsonl; cp "$root"/fit/{short,long,scale-pairs}.jsonl "$out"/data/; cp "$root"/fit/probe-dev.jsonl "$root"/fit/probe-long.jsonl "$out"/data/
cp "$root"/sets/*.json "$out"/sets/; mkdir -p "$out"/rec/e0; cp -L "$root"/rec/e0/*.jsonl "$out"/rec/e0/; cp "$root"/plan.json "$root"/reads.txt "$out"/
for f in last-plan.json last-reads.txt; do [ -f "$root/$f" ] && cp "$root/$f" "$out"/; done  # the sets for the last step: sets/last.json, rec/e0/D3*.jsonl
cat > "$out"/env.sh.example <<'X'
PYTHON=~/venv/bin/python                         # torch and transformers, CUDA; checked with torch 2.15.0+cu132, transformers 5.24.0, safetensors, tokenizers
MODEL=~/models/instinct-2b-37e8252               # srpone/zoowork-instinct-reranker-2b at 37e8252, five files, their sha256 pinned in code/src/.../instinct.py
ADAPTER=~/models/adapter-24l-e2.safetensors      # models/instinct-2b/adapter-24l-e2.safetensors of the repository
X
(cd "$out" && find . -type f ! -path './fit/*' ! -path './log/*' ! -path './read/*' ! -name SHA256SUMS ! -name env.sh ! -name size.txt | LC_ALL=C sort | xargs sha256sum > SHA256SUMS && wc -l < SHA256SUMS && du -sh .)
