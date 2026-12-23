"""Holographic (the engine in this repository, as benchmarks/run_holographic.py drives it) on all ten LoCoMo conversations: as it comes, words only, and with BGE-M3.
    python holographic_locomo.py <locomo10.json> <bge-m3> [workers]      PYTHONPATH=src;benchmarks, from the repository root; one receipt a conversation, done ones are kept"""
import json, sys, threading, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
HERE = Path(__file__).resolve().parent


class Kept:  # one embedding server for every worker: none of them may stop it
    def shutdown(self): pass
    server_close = shutdown


def one(job):
    data, model, port, name, i = job; import locomo_local, run_holographic as rh
    rh._start_bge_server = lambda _: (Kept(), port, "cuda"); fixture = locomo_local.prepare(json.loads(Path(data).read_bytes())[i]); start = time.time()
    rows, meta = rh.run_holographic(fixture, with_keywords=False, embedding_model=Path(model) if name == "holo" else None)
    for r, q in zip(rows, fixture["queries"], strict=True): assert r["qid"] == q["id"]; r.update(gold=q["gold"], category=q["category"])
    (HERE / f"locomo-dated-{i}-{name}.json").write_text(json.dumps(dict(mode=name, index=i, chunks=len(fixture["facts"]), embedded=meta.get("facts_embedded"), rows=rows)), encoding="utf-8", newline="\n")
    asked = [r for r in rows if r["gold"]]; return f"{name} {i}: {sum(bool(set(r['gold']) & set(r['shown'])) for r in asked)}/{len(asked)} hit, {len(fixture['facts'])} facts, {time.time() - start:.0f} s"


def main(data, model, workers=6):
    import run_holographic as rh; from sentence_transformers import SentenceTransformer
    encode, lock = SentenceTransformer.encode, threading.Lock()  # its tokenizer is not made for threads
    def alone(*a, **k):
        with lock: return encode(*a, **k)
    SentenceTransformer.encode = alone; _, port, device = rh._start_bge_server(Path(model)); print("embeddings on", device, flush=True)
    jobs = [(data, model, port, n, i) for i in range(10) for n in ("holo", "holo-words") if not (HERE / f"locomo-dated-{i}-{n}.json").exists()]
    with ProcessPoolExecutor(int(workers)) as pool:
        for f in as_completed([pool.submit(one, j) for j in jobs]): print(f.result(), flush=True)


if __name__ == "__main__": main(*sys.argv[1:])
