"""Re-score all formerly empty first-pointer cases with the original per-question batch shape."""
import json
import os
import sys
import tempfile
from pathlib import Path

from depth_score import candidates, decide
from agents_memory_ledger.engine.semantic import judged_recall as rule
from locomo_local import prepare
from shared_reader import source

out = Path(__file__).parent
directory = Path(sys.argv[3])
results = []
with tempfile.TemporaryDirectory() as tmp:
    os.environ.update(SEMANTIC_DB=str(Path(tmp) / "unused.sqlite"), SEMANTIC_STORE_ID="offline",
                      SEMANTIC_DEVICE="cuda", SEMANTIC_LOG="", SEMANTIC_KEEP_ADAPTER="",
                      SEMANTIC_JUDGE_MODEL=str(Path(sys.argv[2]) / "Qwen3-Reranker-0.6B"),
                      SEMANTIC_JUDGE_ADAPTER=str(Path("models/recall-lora/adapter.safetensors").resolve()))
    from agents_memory_ledger.engine.semantic import managed_server as service
    service.load_judge()
    assert service.STATE["judge"][-1] == "cuda"
    for i, sample in enumerate(source(sys.argv[1])):
        fx = prepare(sample)
        docs = {f["id"]:service.judge_doc(f["content"], "keywords: " + f["id"]) for f in fx["facts"]}
        rows = json.loads((directory / f"inputs-{i}.json").read_bytes())
        prior = json.loads(Path(f"results/locomo-dated-{i}-ledger.json").read_bytes())["rows"]
        for q,row,r in zip(fx["queries"],rows,prior,strict=True):
            assert q["id"] == row["qid"] == r["qid"]
            if r["shown"] or not r["pointers"]:
                continue
            items = candidates(row,5)
            vals = service.judge_scores(q["text"],[docs[d[0]] for d in items])["strict"]
            scores = dict(zip([d[0] for d in items], vals, strict=True))
            full, ptr = decide(row,scores,5)
            ref = r["pointers"][0]
            d = next(d for d in items if d[0] == ref)
            p = rule.probability(scores[ref], d[3], d[1]==0)
            results.append(dict(index=i,qid=q["id"],ref=ref,p=p,strict=scores[ref],
                                reproduced=not full and ptr[:1]==[ref], full=full,pointer=ptr))
assert len(results)==64
print("matched",sum(r["reproduced"] for r in results))
(out/"empty-check.json").write_text(json.dumps(results,indent=1)+"\n",encoding="utf8")
