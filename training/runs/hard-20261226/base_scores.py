"""Writes beside every pair what the bare 2B says of it ("base", the anchor of --kl) and what the shipped adapter says ("was", the anchor of --hold and the probe).
    python base_scores.py <pairs.jsonl> <src dir> <instinct-2b dir> <adapter-24l-e2.safetensors> <out.jsonl>        CUDA
By the product's own reader (INT8, one pass a question). Pairs longer than 2,048 tokens are read all the same, alone in a pass. Goes on where it stopped."""
import itertools, json, os, sys, tempfile, time
from pathlib import Path


def main(pairs, src, base, adapter, out):
    work = Path(tempfile.mkdtemp()); os.environ.update(SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="", SEMANTIC_DEVICE="cuda",
                                                       SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
    sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
    import managed_server as server, wide_judge
    server.STATE["device"] = "cuda"; server.load_judge(); assert server.STATE["judge"] and server.STATE["one_pass"]; model = server.STATE["judge"][1]
    rows = [json.loads(l) for l in Path(pairs).read_text(encoding="utf-8").splitlines()]; done = len(Path(out).read_text(encoding="utf-8").splitlines()) if Path(out).exists() else 0; start = time.time(); asked = 0
    order = sorted(range(len(rows)), key=lambda i: rows[i]["q"]); got = {}
    if done == len(rows): print("all there"); os._exit(0)
    Path(out).unlink(missing_ok=True); some, size = [], 0
    def read(some):
        for on, name in ((True, "was"), (False, "base")):
            wide_judge.switch(model, on)
            for (q, ids), scores in zip(some, server._read_groups([(q, [dict(content=rows[i]["doc"], tags="") for i in ids]) for q, ids in some])):
                for i, v in zip(ids, scores): got.setdefault(i, {})[name] = round(v, 4)
        wide_judge.switch(model, True)
    with server.LOCK:
        for q, ids in itertools.groupby(order, key=lambda i: rows[i]["q"]):
            ids = list(ids); some.append((q, ids)); size += len(ids)
            if size >= 48: read(some); asked += size; some, size = [], 0; print(asked, "of", len(rows), round(time.time() - start), "s", flush=True) if asked % 960 < 48 else None
        if some: read(some)
    assert server.STATE["one_pass"], "the one-pass reader gave up"
    Path(out).write_text("".join(json.dumps(dict(r, **got[i]), ensure_ascii=False) + "\n" for i, r in enumerate(rows)), encoding="utf-8", newline="\n"); print(len(rows), "pairs in", round(time.time() - start), "s", flush=True); os._exit(0)


if __name__ == "__main__": main(*sys.argv[1:])
