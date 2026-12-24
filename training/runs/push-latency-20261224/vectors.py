"""What the vectors of a long message and its sentences cost together, and apart: a short text beside a long one is padded to it.
    python vectors.py <push-sets.json> <src dir> <bge-m3 dir> [messages]"""
import json, os, statistics, sys, time
from pathlib import Path

sets, src, bge, *more = sys.argv[1:]; count = int(more[0]) if more else 40
os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_DB="unused.sqlite", SEMANTIC_STORE_ID="offline", SEMANTIC_DEVICE="cuda", SEMANTIC_LOG="", SEMANTIC_CACHE="none")
sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
import numpy as np
import torch
import managed_server as server
from agents_memory_ledger import user_input
from agents_memory_ledger.engine.semantic import pieces

server.load_model(); server.STATE["window"] = 4; model = server.STATE["model"]; long = [m[2] for m in json.loads(Path(sets).read_text(encoding="utf-8"))["dev"][0]["messages"] if m[1] != "clean"]
encode = lambda texts, size: np.asarray(model.encode(texts, normalize_embeddings=True, show_progress_bar=False, batch_size=size), dtype=np.float32)
ways = {"together, as now": lambda q, s: server._vectors([q, *s]), "the message, then its sentences": lambda q, s: np.concatenate([server._vectors([q]), server._vectors(s)]),
        "the message, then its sentences 32 at once": lambda q, s: np.concatenate([encode([q], 1), encode(s, 32)]), "together, 16 at once": lambda q, s: encode([q, *s], 16)}
got, off = {}, {}; some = long[::max(1, len(long) // count)][:count]
for n, text in enumerate(some[:4] + some):
    q, s = user_input.ends(text, 500), pieces.split(text); first = None
    if len(s) < 2: continue
    for w, f in (list(ways.items()) if n % 2 else list(ways.items())[::-1]):
        torch.cuda.synchronize(); t = time.perf_counter(); v = f(q, s); ms = (time.perf_counter() - t) * 1000
        if n >= 4: got.setdefault(w, []).append(ms); off.setdefault(w, []).append(v)
print(len(got["together, as now"]), "messages,", statistics.median(len(pieces.split(t)) for t in some), "sentences each")
for w in ways: print(f"{w:44s} median {statistics.median(got[w]):5.1f} ms, mean {statistics.mean(got[w]):5.1f} | cosine to the present vectors at least {min(float((a * b).sum(1).min()) for a, b in zip(off[w], off['together, as now'])):.5f}")
os._exit(0)
