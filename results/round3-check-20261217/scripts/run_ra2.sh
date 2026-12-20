#!/usr/bin/env bash
# R-A2: wait for the R-A1 trace queue, then the three registered runs, then the old-guidance arm (all traced)
set -u
S="C:/Users/52827/AppData/Local/Temp/claude/820d6cc01b1de144/6bf0a412-3362-4529-9b49-dfcc9436b9f4/scratchpad"
M="D:/env-new/claude-home/projects/C--aiprojects-agents-memory-ledger/memory/recall-acceptance-2"
R=results/recall-acceptance-20261217
cd /c/aiprojects/agents-memory-ledger
until grep -q "trace done" "$S/trace-kw.log"; do sleep 20; done
sleep 10
export AML_BENCH_INSTINCT="$LOCALAPPDATA\\ledger-eval\\instinct-2b-37e8252"
export PYTHONPATH="$S/trace;src;benchmarks"
mkdir -p "$S/ra2-trace"
for arm in main oldkw; do
  for mode in ledger-2b-e3-int8 ledger-2b-int8 ledger; do
    out="$R/runs"; keys=""
    [ "$arm" = oldkw ] && { out="$R/runs-oldkw"; keys="$M"; }
    [ -f "$out/$mode.json" ] && continue
    echo "== R-A2 $arm $mode $(date +%T)"
    DECIDE_TRACE="$S/ra2-trace/$arm-$mode.jsonl" "D:/python/python.exe" -u $R/run_acceptance.py "$mode" "$M/R-A2.json" 'C:\aiprojects\hermes-optimization\vendor\models' "$out" $keys 2>&1 | grep -v "^{" | tail -1
  done
done
echo "R-A2 done $(date +%T)"
