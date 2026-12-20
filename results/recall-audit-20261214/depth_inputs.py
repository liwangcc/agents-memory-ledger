"""Record LoCoMo first-hop inputs without any answer labels or calls to a running service."""
from pathlib import Path
import json
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from agents_memory_ledger import config
from agents_memory_ledger.core import Memory
from agents_memory_ledger.engine.semantic import judged_recall as rule
from locomo_local import prepare
from shared_reader import source


def collect(fixture, model, root):
    settings = config.engine_settings(config.load(root, {}))
    settings.update(semantic_enabled=False, semantic_judge=True, semantic_two_hop=False)
    memory = Memory(root, settings, mapped_facts=False)
    provider = memory.provider
    try:
        ids = {}
        for f in fixture["facts"]:
            r = memory.call("fact_store", dict(action="add", origin="said", title=f["id"],
                                               content=f["content"], keywords=[]))
            assert r["status"] == "added"
            ids[r["fact_id"]] = f["id"]
        db = provider.store.read("SELECT fact_id, content, tags FROM facts ORDER BY fact_id")
        assert len(db) == len(ids)
        docs = [row["content"] + " " + (row["tags"] or "") for row in db]
        assert all(row["tags"] == "keywords: " + ids[row["fact_id"]] for row in db)
        vectors = model.encode(docs, batch_size=16, normalize_embeddings=True,
                               show_progress_bar=False).astype(np.float32)
        fids = [row["fact_id"] for row in db]
        provider._sem_enabled = True
        rows = []

        def send(route, data, timeout):
            if route == "/health":
                return {"ok": True, "judge": True, "device": "cuda"}
            assert route == "/judge" and data["query"] == query["text"] and data["k"] in (10, 0)
            candidates = list(dict.fromkeys(data["ids"] + (order[:20] if data["k"] else [])))
            return {"facts": [dict(fact_id=i, cos=cos[i], rank=rank[i]) for i in candidates]}

        def record(facts, base, words, ask, tau, cap, addable):
            assert tau == .55 and cap == 7
            rows.append(dict(qid=query["id"], ask=ask, base=[ids[i] for i in base],
                             docs=[[ids[f["fact_id"]], f["rank"], round(f["cos"], 8),
                                    int(f["fact_id"] in words), int(bool(addable(f["fact_id"])))]
                                   for f in facts]))
            return [], []

        provider.transport = send
        # The in-process index was built for exactly this temporary database above.
        assert len(vectors) == len(fids) and np.isfinite(vectors).all()
        memory._lacking = lambda: len(fids) - len(vectors)
        with patch.object(rule, "decide", record):
            for query in fixture["queries"]:
                qv = model.encode([query["text"]], normalize_embeddings=True, show_progress_bar=False)[0]
                cos = dict(zip(fids, (vectors @ qv.astype(np.float32)).tolist(), strict=True))
                order = sorted(fids, key=cos.get, reverse=True)
                rank = {fid: n for n, fid in enumerate(order)}
                n = len(rows)
                r = memory.recall(query["text"], session_id="test-" + query["id"],
                                  agent="benchmark", source="explicit")
                assert not r["degraded"], (query["id"], r.get("degraded_reason"))
                if len(rows) == n:
                    assert r["stages"]["judge"] == "skipped"
                    rows.append(dict(qid=query["id"], ask=False, base=[], docs=[]))
                assert len(rows) == n + 1
        return rows
    finally:
        memory.close()


if __name__ == "__main__":
    samples = source(sys.argv[1])
    directory = Path(sys.argv[3])
    directory.mkdir(exist_ok=True)
    model = SentenceTransformer(str(Path(sys.argv[2]) / "bge-m3"), device="cuda",
                                model_kwargs={"torch_dtype": torch.float16}, local_files_only=True)
    for index, sample in enumerate(samples):
        print("extracting", index, flush=True)
        with tempfile.TemporaryDirectory() as folder:
            inputs = collect(prepare(sample), model, Path(folder))
        print(index, len(inputs), sum(r["ask"] for r in inputs), flush=True)
        (directory / f"inputs-{index}.json").write_text(json.dumps(inputs), encoding="utf8")
