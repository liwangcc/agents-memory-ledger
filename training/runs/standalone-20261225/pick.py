"""Which messages the check can touch at all: the whole message reads a fact under 0 that is still given on the bonus for the closest or for words.

    python pick.py <the recordings of push-limits-20261225/record.py>        beside src/; writes only.json, for gate.py's ONLY"""
import json, sys
from pathlib import Path
sys.path.insert(0, "src")
from agents_memory_ledger.engine.semantic import judged_recall as j
import inspect
rec = Path(sys.argv[1]); names = {"W1": ["W1-real"], "W2": ["W2-real"], "D1": ["D1"], "W1n": ["W1n"], "W2n": ["W2n"], "W1-long": ["W1l"], "W2-long": ["W2l"], "alone": ["alone-0", "alone-1"], "gpt": ["gpt"], "old": ["old"], "chat": ["chat"], "dated": ["dated-0", "dated-1"], "one": ["one-0", "one-1"], "two": ["two"]}
out = {}
for name, files in names.items():
    rows = [json.loads(l) for f in files for l in (rec / (f + ".jsonl")).read_text(encoding="utf-8").splitlines()]
    pick = [r["id"] for r in rows if any(x[0] == "whole" and x[6] < 0 and j.probability(x[6], bool(x[4]), x[3] == 0) >= .08 for x in r["reads"])]
    out[name] = pick; print(name, len(rows), "->", len(pick), "given", sum(len(r["given"]) for r in rows))
json.dump(out, open("only.json", "w")); print(inspect.getsource(j.probability)[:600])
