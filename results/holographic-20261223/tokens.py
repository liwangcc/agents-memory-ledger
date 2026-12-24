"""Evidence share, noise tokens and body tokens as benchmarks/cross16_fill.py counts them, for the rows measured here; the archived rows come first, to check against the published ones.
    python tokens.py <locomo10.json> <tokenizer.json of a Qwen2.5 or Qwen3 model>      from the repository root, PYTHONPATH=src;benchmarks"""
import json, sys
from functools import cache
from pathlib import Path
from statistics import mean
from tokenizers import Tokenizer
from locomo_local import prepare
import cross16_fill as c
tok = Tokenizer.from_file(sys.argv[2])
facts = [{f["id"]: f["content"] for f in prepare(s)["facts"]} for s in json.loads(Path(sys.argv[1]).read_bytes())]
size = cache(lambda i, k: len(tok.encode(facts[i][k], add_special_tokens=False).ids)); joined = cache(lambda i, ids: len(tok.encode("\n".join(facts[i][k] for k in ids), add_special_tokens=False).ids))
def cells(rows):
    ev = [(i, r) for i, r in rows if r["category"] != 5 and r["gold"]]; body = sum(size(i, k) for i, r in ev for k in r["shown"]); good = sum(size(i, k) for i, r in ev for k in r["shown"] if k in r["gold"])
    return dict(n=len(ev), hits=sum(bool(set(r["shown"]) & set(r["gold"])) for _, r in ev), share=round(100 * good / body, 2), noise=round((body - good) / len(ev), 1), body=round(body / len(ev), 1), joined=round(mean(joined(i, tuple(r["shown"])) for i, r in rows), 1), bodies=round(mean(len(r["shown"]) for _, r in rows), 2))
for m in ("ledger-2b-int8", "ledger-2b-int8-fill5", "hindsight-local", "mem0", "claudemem"): print("archived", m, cells([(i, r) for i in range(10) for r in c.retrieval(i, m)]))
for m in ("push-int8-now", "wide-int8", "holo", "holo-words"): print("today", m, cells([(i, r) for i in range(10) for r in json.loads(Path(f"results/holographic-20261223/locomo-dated-{i}-{m}.json").read_bytes())["rows"]]))
