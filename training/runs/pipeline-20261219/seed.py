"""Copy the raw scores of results/rerank-cross-20261219 into this study's score cache (no model, no gold).

Those runs scored the questions of each library against BGE-M3 top 20 plus BM25 top 20 ("wide") and against the
2026-12-18 fixed pool ("fixed"). The same (question, body) pair has the same score wherever it is asked from."""
import json

from pipe import CROSS_OUT, SCORES, WORK, libraries, load
from common import qid  # noqa: E402 - rerank-cross


def main():
    assert not SCORES.exists(), "the cache exists"
    WORK.mkdir(exist_ok=True)
    keys = {s: {qid(s, q["key"]): q["key"] for lib in libs for q in lib["queries"]}
            for s, libs in libraries().items()}
    lines = 0
    with SCORES.open("w", encoding="utf-8") as out:
        for stage in ("wide", "fixed"):
            pools = load(CROSS_OUT / f"pools/{stage}.json")
            pools = pools.get("pools", pools)
            for path in sorted((CROSS_OUT / "scores" / stage).glob("*.json")):
                raw = load(path)
                if raw["status"] != "complete":
                    continue
                for suite, by_q in raw["scores"].items():
                    for q, scores in by_q.items():
                        key = keys[suite][q]
                        pre = key.split("/")[0] + "|" if suite == "locomo" else ""
                        docs = [pre + d for d in pools[suite][q]]
                        assert len(docs) == len(scores)
                        out.write(json.dumps(dict(g=raw["group"], v="plain", q=key, d=docs, s=scores,
                                                  src=f"rerank-cross/{stage}")) + "\n")
                        lines += 1
    print("SEEDED", lines)


if __name__ == "__main__":
    main()
