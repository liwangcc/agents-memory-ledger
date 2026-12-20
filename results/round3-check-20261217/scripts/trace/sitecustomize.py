"""Test-only: with DECIDE_TRACE=<file>, append every judged recall's gate inputs and output as one JSON line.

On PYTHONPATH for benchmark services only; the sidecar starts with -I and never loads it. Records the query, the base
block, the word stream's ids, ask, the /judge rows (fact_id, strict, cos, rank), which candidates outside the block
pass the base's checks, and what decide() showed and listed."""
import json
import os
import threading

PATH = os.environ.get("DECIDE_TRACE")
if PATH:
    from agents_memory_ledger.engine import semantic as _semantic
    from agents_memory_ledger.engine.semantic import judged_recall as _jr

    _local = threading.local()
    _block, _decide = _semantic.SemanticHolographicProvider._judge_block, _jr.decide

    def _traced_block(self, query, *args, **kwargs):
        _local.query = query
        try:
            return _block(self, query, *args, **kwargs)
        finally:
            _local.query = None

    def _traced_decide(facts, base, words, ask, tau, cap, addable, *rest):
        shown, listed = _decide(facts, base, words, ask, tau, cap, addable, *rest)
        outside = [f["fact_id"] for f in facts if f["fact_id"] not in set(base) and "strict" in f]
        record = dict(query=getattr(_local, "query", None), base=list(base), words=sorted(words), ask=ask, tau=tau,
                      cap=cap, rows=[{k: f.get(k) for k in ("fact_id", "strict", "cos", "rank")} for f in facts],
                      addable=[i for i in outside if addable(i)], shown=list(shown), pointers=list(listed),
                      profile=rest[0] if rest else None)
        with open(PATH, "a", encoding="utf-8") as out:
            out.write(json.dumps(record) + "\n")
        return shown, listed

    _semantic.SemanticHolographicProvider._judge_block = _traced_block
    _jr.decide = _traced_decide
