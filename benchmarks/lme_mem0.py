"""LongMemEval-S. A new local Qdrant collection per question. No inference on add."""

import argparse
import importlib.util
import tempfile
import time
from pathlib import Path

from lme_cases import cases, run_cases
from local_peers import make_memory


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["mem0", "mem0-plus"])
    p.add_argument("data", type=Path)
    p.add_argument("model")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    for pkg in ("fastembed", "spacy", "en_core_web_sm"):
        assert bool(importlib.util.find_spec(pkg)) == (args.mode == "mem0-plus")
    dataset = cases(args.data)[: args.limit]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        memory = make_memory(Path(tmp), args.model)
        store = memory.vector_store
        encoder = memory.embedding_model
        original = encoder.embed

        def lookup(project, facts, question):
            # Separate the collections as well as user IDs to isolate BM25 statistics.
            store.collection_name = project
            store.create_col(store.embedding_model_dims, store.on_disk)
            bodies = list(facts.values())
            vectors = {}
            # Only the write path uses native batched embeddings. Read path is unchanged.
            for start in range(0, len(bodies), 12):
                batch = bodies[start : start + 12]
                vectors.update(zip(batch, encoder.embed_batch(batch), strict=True))

            def cached(text, memory_action=None):
                assert memory_action == "add"
                return vectors[text]

            encoder.embed = cached
            try:
                rows = memory.add([{"role": "user", "content": text} for text in bodies], user_id=project, infer=False)[
                    "results"
                ]
            finally:
                encoder.embed = original
            mapping = {}
            for (k, body), row in zip(facts.items(), rows, strict=True):
                assert row["memory"] == body
                mapping[row["id"]] = k
            assert len(mapping) == len(facts)
            assert store.client.count(collection_name=project).count == len(facts)
            if args.mode == "mem0-plus":
                assert store._bm25_encoder is not None
            start = time.perf_counter()
            results = memory.search(question, filters={"user_id": project}, top_k=5)["results"]
            ms = (time.perf_counter() - start) * 1000
            ids = [mapping[r["id"]] for r in results]
            store.delete_col()
            return ids, ms

        try:
            run_cases(dataset, Path("results/full-local") / f"lme-{args.mode}.jsonl", lookup)
        finally:
            store.client.close()


if __name__ == "__main__":
    main()
