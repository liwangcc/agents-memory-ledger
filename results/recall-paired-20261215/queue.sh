#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
name=$1
[[ "$name" == 2b || "$name" == 08 ]]
exec 9>"$HOME/.ledger-paired-1215-$name.lock"
flock -n 9 || exit 12
date -u
if [[ ! -e "$name/e3.json" ]]; then
    bash run.sh "$name" train24
fi
for e in 2 1 3 0.5 1.5 2.5; do
    bash run.sh "$name" evaluate 16 "$e"
done
date -u
echo "complete $name"
