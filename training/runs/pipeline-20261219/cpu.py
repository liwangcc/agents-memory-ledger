"""How fast the small cross-encoder reads on a CPU (no CUDA in this process): the product's wide pool for the first
LoCoMo questions, read the way score.py reads it. Prints pairs a second and seconds a question by thread count."""
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch  # noqa: E402

from lab import pool, ranks, stores  # noqa: E402
from common import HS  # noqa: E402 - rerank-cross


def main(threads):
    from sentence_transformers import CrossEncoder
    torch.set_num_threads(threads)
    model = CrossEncoder(str(HS), device="cpu", activation_fn=torch.nn.Identity())
    r, work = ranks("locomo"), []
    for lib in stores("locomo")[:1]:
        for q in lib["queries"][:60]:
            work.append((q["q"], [lib["facts"][k] for k in pool(r[q["key"]], 40, 10)]))
    for q, docs in work[:3]:
        model.predict([(q, d) for d in docs], batch_size=16, show_progress_bar=False)
    took, pairs = [], 0
    for q, docs in work:
        start = time.perf_counter()
        model.predict([(q, d) for d in docs], batch_size=16, show_progress_bar=False)
        took.append(time.perf_counter() - start)
        pairs += len(docs)
    took.sort()
    print(f"threads {threads}: {pairs / sum(took):.0f} pairs/s, {pairs / len(work):.1f} pairs a question, "
          f"p50 {took[len(took) // 2] * 1000:.0f} ms, p95 {took[int(len(took) * .95)] * 1000:.0f} ms", flush=True)


if __name__ == "__main__":
    assert not torch.cuda.is_available()
    for n in map(int, sys.argv[1:] or ["4"]):
        main(n)
