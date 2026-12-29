#!/usr/bin/env bash
# Trains and measures the 2B judge with contexts to 2,048 tokens on a card of 40 GB and more (RTX A6000), with nothing to be typed but this:
#   bash run.sh            everything: check, size, fit, measure, last
#   bash run.sh check      the card, the software and every file's sha256
#   bash run.sh size       the largest pass the card has room for -> size.txt
#   bash run.sh fit        two arms, each two epochs: "mlp" and "attn"; an arm that has its e2.safetensors is not run again
#   bash run.sh measure    every epoch read by the product's reader: pairs nobody trained on, told apart by length, then the picking rule of ../PICK.md on the product's readings, both halves together
#   bash run.sh last       what the rule took, and that alone, on R-D3: once, the answer stays in read/last.txt. The 3080's r3e2 was asked on it on 2026-12-27, so it says how things stand, not that a weight has passed
# It goes on where it stopped. PYTHON, MODEL and ADAPTER may be set; without them env.sh beside this file says where they are.
set -euo pipefail; cd "$(dirname "$0")"; [ -f env.sh ] && . ./env.sh; mkdir -p fit log read
: "${PYTHON:?the Python with torch and transformers}" "${MODEL:?the folder of the pinned Instinct 2B}" "${ADAPTER:?adapter-24l-e2.safetensors}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 SHIPPED_ADAPTER=$ADAPTER PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY="$PYTHON -B -u -X utf8"
OPTS="--longest 2048 --pairs 16 --cut --epochs 2 --warmup 100 $(cat recipe.txt)"

check() {
  sha256sum --quiet -c SHA256SUMS && echo "files: all as they were packed"
  $PY - <<'P'
import sys, torch, transformers
assert torch.cuda.is_available(), "no CUDA card is seen"
card = torch.cuda.get_device_properties(0); print("card:", card.name, card.total_memory >> 20, "MiB | torch", torch.__version__, "| transformers", transformers.__version__)
if card.total_memory < 40 << 30: sys.exit("this card has less than 40 GB: LIMIT=1 bash run.sh goes on all the same, with smaller passes")
assert torch.cuda.is_bf16_supported(), "no bfloat16"
P
}
size() {
  [ -s size.txt ] && { echo "size: $(cat size.txt) tokens a pass (size.txt)"; return; }
  for t in 32768 24576 16384 12288 8192 6144; do  # 16 pairs of 2,048 are the most a step has
    if $PY code/fit_hard.py data/all.jsonl code/src "$MODEL" "$ADAPTER" fit/none $OPTS --attn --tokens $t --try-size 2> log/size-$t.err | tail -1; then [ $t = 32768 ] && echo $t > size.txt || echo $((t * 85 / 100)) > size.txt; echo "size: $(cat size.txt) tokens a pass"; return; fi
  done; echo "not even 6144 tokens go through: see log/size-6144.err"; exit 1
}
fit() {
  for arm in mlp attn; do
    [ -f fit/$arm/e2.safetensors ] && { echo "$arm: there already"; continue; }
    rm -rf fit/$arm; echo "$arm: started $(date +%T), log/$arm.log"; $PY code/fit_hard.py data/all.jsonl code/src "$MODEL" "$ADAPTER" fit/$arm $OPTS --tokens "$(cat size.txt)" $([ $arm = attn ] && echo --attn) > log/$arm.log 2>&1 || { echo "$arm broke off:"; tail -3 log/$arm.log; exit 1; }; tail -1 log/$arm.log
  done
}
measure() {
  names=(e2="$ADAPTER"); for arm in mlp attn; do for e in 1 2; do [ -f fit/$arm/e$e.safetensors ] && names+=("$arm-e$e=fit/$arm/e$e.safetensors"); done; done
  for part in long dev; do echo "== $part: pairs nobody trained on"; $PY code/read_pairs.py data/probe-$part.jsonl code/src "$MODEL" read/$part "${names[@]}" 2> log/read-$part.err; done
  for n in "${names[@]:1}"; do d=${n%%=*}; [ -f rec/$d/.done ] && continue; while read -r sets line; do $PY code/reread.py "$sets" code/src "$MODEL" "${n#*=}" rec/$d $line > log/reread-$d.log 2>&1; done < reads.txt; touch rec/$d/.done; done
  echo "== back on the shipped adapter's scale: a rising line from pairs of banks that are trained on, no label used"; $PY code/read_pairs.py data/scale-pairs.jsonl code/src "$MODEL" read/scale "${names[@]:1}" 2> log/read-scale.err | tail -1
  for n in "${names[@]:1}"; do $PY code/rescale.py data/scale-pairs.jsonl read/scale/${n%%=*}.json read/scale/${n%%=*}-knots.json; done
  $PY - "${names[@]:1}" <<'P'
import json, sys
plan = json.load(open("plan.json", encoding="utf-8")); plan["scale"] = {n.split("=")[0]: f"read/scale/{n.split('=')[0]}-knots.json" for n in sys.argv[1:]}; json.dump(plan, open("read/plan.json", "w", encoding="utf-8"), indent=1)
P
  echo "== the picking rule (PICK.md)"; BOTH=1 $PY code/pick_hard.py read/plan.json e0 $(for n in "${names[@]:1}"; do echo "${n%%=*}"; done) | tee read/pick.txt
}
last() {
  [ -f last-plan.json ] || { echo "== no last sets in this folder"; return; }
  [ -s read/last.txt ] && { echo "== looked at already, and once is all:"; cat read/last.txt; return; }
  n=$(sed -n "s/^TAKEN ([0-9.-]*, '\([^']*\)'.*| beats the control.*/\1/p" read/pick.txt); [ "$n" ] || { echo "== nothing was taken that beats the shipped adapter (read/pick.txt): the last sets stay closed"; return; }
  $PY code/reread.py sets/last.json code/src "$MODEL" "fit/${n%-e*}/e${n##*-e}.safetensors" rec/$n $(cat last-reads.txt) > log/last.log 2>&1
  echo "== $n on R-D3 (one weight before it was asked on it)"; LAST=last-plan.json $PY code/pick_hard.py read/plan.json e0 $n | sed -n '/^THE LAST EXAM/,$p' | tee read/last.txt
}
case ${1:-all} in all) [ "${LIMIT:-}" ] && { check || true; } || check; size; fit; measure; last;; check|size|fit|measure|last) $1;; *) sed -n 2,9p "$0";; esac
