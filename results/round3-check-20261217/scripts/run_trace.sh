#!/usr/bin/env bash
# usage: run_trace.sh <kw|nokw> <mode>...   R-A1 explicit with the gate inputs traced (diagnostics only, not scored)
set -u
S="C:/Users/52827/AppData/Local/Temp/claude/820d6cc01b1de144/6bf0a412-3362-4529-9b49-dfcc9436b9f4/scratchpad"
SET="D:/env-new/claude-home/projects/C--aiprojects-agents-memory-ledger/memory/recall-acceptance-1/R-A1.json"
variant=$1; shift
cd /c/aiprojects/agents-memory-ledger
export AML_BENCH_INSTINCT="$LOCALAPPDATA\\ledger-eval\\instinct-2b-37e8252"
export PYTHONPATH="$S/trace;src;benchmarks;results/recall-acceptance-20261216"
mkdir -p "$S/ra-trace"
for mode in "$@"; do
  [ -f "$S/ra-trace/$variant/$mode.json" ] && continue
  echo "== trace $variant $mode $(date +%T)"
  DECIDE_TRACE="$S/ra-trace/$variant-$mode.jsonl" "D:/python/python.exe" -u "$S/ra_run.py" "$mode" "$SET" "$variant" 'C:\aiprojects\hermes-optimization\vendor\models' "$S/ra-trace" 2>&1 | grep -v "^{" | tail -1
  echo "records $(wc -l < "$S/ra-trace/$variant-$mode.jsonl")"
done
echo "trace done $(date +%T)"
