#!/usr/bin/env bash
# From Git Bash: loop.sh <dev|test> <push|asked> <groups>; starts run.py again where it stopped, at most 5 times.
cd "$(dirname "$0")/../../.."
for try in 1 2 3 4 5; do
  got=$(MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -u root --exec bash training/runs/prompt-noise-20261221/run.sh "$@" 2>&1 | tr -d '\0' |
        grep -a -E "queries|store|rror|^finished|^[0-9]+ [0-9]+ s" | cut -c1-200)
  echo "try $try: $(echo "$got" | grep -a -E "queries|rror|finished" | tail -4)"
  echo "$got" | grep -q "^finished" && exit 0
done
exit 1
