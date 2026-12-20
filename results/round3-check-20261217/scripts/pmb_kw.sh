#!/usr/bin/env bash
# usage: pmb_kw.sh <mode>...   PrecisionMemBench with agent-written keywords: single-turn then session, one mode at a time
set -u
S="C:/Users/52827/AppData/Local/Temp/claude/820d6cc01b1de144/6bf0a412-3362-4529-9b49-dfcc9436b9f4/scratchpad"
REPO=/c/aiprojects/agents-memory-ledger
for mode in "$@"; do
  root="$S/pmb-stores-kw-$mode"
  [ -f "$S/session-retrieval-report-kw-$mode.json" ] && continue
  echo "== pmb kw $mode $(date +%T)"
  LEDGER_PMB_KEYWORDS="$S/kw-input/keywords.json" bash "$S/start_wrapper.sh" "$mode" person 8090 "$root" > "$S/wrapper-kw-$mode.log" 2>&1 &
  until grep -q "on 8090" "$S/wrapper-kw-$mode.log"; do
    grep -q "Error" "$S/wrapper-kw-$mode.log" && { cat "$S/wrapper-kw-$mode.log"; exit 1; }
    sleep 1
  done
  for suite in retrieval session-retrieval; do
    (cd "$S/pmb-src" && MEMORY_PROVIDER=ledger RESEED=true npx ava --timeout=60m "src/$suite.external.eval.test.ts" > "$S/pmb-$suite-kw-$mode.log" 2>&1)
    cp "$S/pmb-src/test-results/$suite-report-ledger.json" "$S/$suite-report-kw-$mode.json"
    cp "$root/test-user/logs/service.log" "$S/service-kw-$mode-$suite.log"
    echo "$suite: recalls $(grep -c 'POST /v1/recall' "$root/test-user/logs/service.log") degraded $(grep -c 'degraded=yes' "$root/test-user/logs/service.log")"
  done
  pid=$(netstat -ano | grep -E "127.0.0.1:8090\s.*LISTENING" | awk '{print $NF}' | head -1)
  [ -n "$pid" ] && taskkill //PID "$pid" //F > /dev/null
  for u in test-user other-user; do (cd "$REPO" && .venv/Scripts/python -m agents_memory_ledger service stop --data-dir "$root/$u" > /dev/null 2>&1); done
  grep "ERROR" "$S/wrapper-kw-$mode.log" | head -3
  sleep 5
done
echo "pmb kw done $(date +%T)"
