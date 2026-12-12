import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path

from locomo_local import prepare

os.environ.update(
    HINDSIGHT_API_LLM_PROVIDER="none",
    HINDSIGHT_API_EMBEDDINGS_LOCAL_MODEL=sys.argv[2],
    HINDSIGHT_API_RERANKER_PROVIDER="local" if len(sys.argv) > 3 else "rrf",
    HINDSIGHT_API_RETAIN_EXTRACTION_MODE="verbatim",
    HINDSIGHT_API_ENABLE_OBSERVATIONS="false",
    HF_HUB_OFFLINE="1",
    LITELLM_LOCAL_MODEL_COST_MAP="True",
)
if len(sys.argv) > 3:
    os.environ["HINDSIGHT_API_RERANKER_LOCAL_MODEL"] = sys.argv[3]
from hindsight_api.engine.memory_engine import MemoryEngine
from hindsight_api.models import RequestContext


async def longmemeval(engine, ctx, data):
    from lme_cases import cases

    out = Path("results/full-local/lme-hindsight-local.jsonl")
    finished = {json.loads(s)["qid"] for s in out.read_bytes().splitlines()} if out.exists() else set()
    with out.open("a", encoding="utf8") as f:  # noqa: ASYNC230 - serial benchmark, one receipt per query
        for i, case in enumerate(cases(data)):
            if case["qid"] in finished:
                continue
            bank = case["project"]
            facts = case["facts"]
            docs = [{"content": v, "document_id": k} for k, v in facts.items()]
            for offset in range(0, len(docs), 32):
                batch = docs[offset : offset + 32]
                added = await engine.retain_batch_async(bank, batch, request_context=ctx)
                assert len(added) == len(batch) and all(added)
            start = time.perf_counter()
            res = await engine.recall_async(bank, case["q"], request_context=ctx)
            ms = (time.perf_counter() - start) * 1000
            ids = [hit.document_id for hit in res.results[:5]]
            assert len(set(ids)) == len(ids) and all(k in facts for k in ids)
            assert all(facts[h.document_id].strip() == h.text.strip() for h in res.results[:5])
            f.write(json.dumps({"qid": case["qid"], "shown": ids, "ms": ms, "count": len(facts)}) + "\n")
            f.flush()
            print(i, len(facts), len(ids), round(ms, 1), flush=True)


async def main():
    index = int(os.environ.get("LOCOMO_INDEX", "0"))
    ctx = RequestContext()
    engine = MemoryEngine(db_url=f"pg0://amlbench{uuid.uuid4().hex[:12]}:49826", memory_llm_provider="none")
    try:
        await engine.initialize()
        print("initialized", flush=True)
        if os.environ.get("AML_BENCH_LME") == "1":
            assert len(sys.argv) > 3
            await longmemeval(engine, ctx, sys.argv[1])
            return
        fixture = prepare(json.loads(Path(sys.argv[1]).read_bytes())[index])
        facts = fixture["facts"]
        lookup = {f["content"]: f["id"] for f in facts}
        assert len(lookup) == len(facts)
        for i in range(0, len(facts), 32):
            result = await engine.retain_batch_async(
                "demo",
                [{"content": f["content"], "document_id": f["id"]} for f in facts[i : i + 32]],
                request_context=ctx,
            )
            print(i, str(result)[:55], flush=True)
        rows = []
        for q in fixture["queries"]:
            start = time.perf_counter()
            result = await engine.recall_async("demo", q["text"], request_context=ctx)
            ms = (time.perf_counter() - start) * 1000
            if not rows:
                print(str(result)[:500], flush=True)
            shown = [lookup[item.text] for item in result.results[:5]]
            rows.append({"qid": q["id"], "gold": q["gold"], "category": q["category"], "shown": shown, "ms": ms})
        mode = "hindsight-local" if len(sys.argv) > 3 else "hindsight"
        Path(f"results/locomo-dated-{index}-{mode}.json").write_text(json.dumps({"rows": rows}, indent=1))
    finally:
        await engine.close()


asyncio.run(main())
