"""BGE-M3 dense vectors of every body and every question (WSL, CUDA). FP32, batch 8, normalized: as the archived
pools were built. Saved once to work/vectors-<suite>.npz, so every recall depth is recomputed offline afterwards."""
import numpy as np
from sentence_transformers import SentenceTransformer

from pipe import SUITES, WORK, libraries, text_id  # also puts rerank-cross on the path
from common import BGE  # noqa: E402 - rerank-cross


def main():
    WORK.mkdir(exist_ok=True)
    model = SentenceTransformer(str(BGE), device="cuda", local_files_only=True)
    for suite, libs in libraries().items():
        path = WORK / f"vectors-{suite}.npz"
        if path.exists():
            print(suite, "exists", flush=True)
            continue
        texts = list(dict.fromkeys([t for lib in libs for t in lib["facts"].values()]
                                   + [q["q"] for lib in libs for q in lib["queries"]]))
        vectors = model.encode(texts, normalize_embeddings=True, batch_size=8, show_progress_bar=False)
        np.savez(path, ids=np.array([text_id(t) for t in texts]), vectors=vectors.astype(np.float32))
        print(suite, vectors.shape, flush=True)
    print("VECTORS READY")


if __name__ == "__main__":
    assert SUITES
    main()
