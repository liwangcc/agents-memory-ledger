"""The closest facts of each question by BGE-M3, whole stores: what a deeper pool would read.
    python dense.py <sets.json> <bge-m3 dir> <out.json> [facts kept a question]"""
import json, sys
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

sets, bge, out, keep = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 200
model, near = SentenceTransformer(bge, device="cuda"), {}
model.half()
encode = lambda texts: np.asarray(model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False), dtype=np.float32)
for name, stores in json.loads(Path(sets).read_text(encoding="utf-8")).items():
    if name == "lme": continue  # only the facts that were read are kept of it
    for s in stores:
        ids = list(s["facts"]); cosine = encode([q["q"] for q in s["questions"]]) @ encode(list(s["facts"].values())).T
        for q, row in zip(s["questions"], cosine):
            near[f"{name}|{q['key']}"] = [ids[i] for i in np.argsort(-row, kind="stable")[:keep]]
    print(name, len(near), flush=True)
Path(out).write_text(json.dumps(near), encoding="utf-8")
