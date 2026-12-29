"""Labelled pairs read by one or more adapters through the product's own reader (INT8, one pass a question): how well each tells what is to be given, by set and by length.
    python read_pairs.py <pairs.jsonl> <src dir> <instinct-2b dir> <out dir> <name>=<adapter.safetensors> ...        CUDA; name=bare: the 2B without an adapter
<out dir>/<name>.json holds the readings, {place of the pair: logit}; a name that is there already is not read again. The first name is what the others are held against."""
import hashlib, itertools, json, os, subprocess, sys, tempfile, time
from collections import defaultdict
from pathlib import Path

SHIPPED = "3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2"


def read(pairs, src, base, adapter, out):
    work = Path(tempfile.mkdtemp()); bare = adapter == "bare"; adapter = os.environ["SHIPPED_ADAPTER"] if bare else adapter
    os.environ.update(SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="", SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
    sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
    import instinct, managed_server as server, wide_judge
    instinct._ADAPTERS.setdefault(hashlib.sha256(Path(adapter).read_bytes()).hexdigest(), instinct._ADAPTERS[SHIPPED]); server.STATE["device"] = "cuda"; server.load_judge(); assert server.STATE["judge"] and server.STATE["one_pass"]; wide_judge.switch(server.STATE["judge"][1], not bare)
    rows = [json.loads(l) for l in Path(pairs).read_text(encoding="utf-8").splitlines()]; order = sorted(range(len(rows)), key=lambda i: rows[i]["q"]); got, start = {}, time.time()
    with server.LOCK:
        for q, ids in itertools.groupby(order, key=lambda i: rows[i]["q"]):
            ids = list(ids)
            for i, v in zip(ids, server._read_groups([(q, [dict(content=rows[i]["doc"], tags="") for i in ids])])[0]): got[i] = round(v, 4)
    assert server.STATE["one_pass"], "the one-pass reader gave up"; Path(out).write_text(json.dumps(got)); print(Path(out).stem, len(got), "pairs in", round(time.time() - start), "s", flush=True); os._exit(0)


def auc(yes, no):
    """Of a pair to give and one not to, how often the first reads higher; ties count half."""
    import bisect
    no = sorted(no); return sum(bisect.bisect_left(no, v) + .5 * (bisect.bisect_right(no, v) - bisect.bisect_left(no, v)) for v in yes) / max(1, len(yes) * len(no))


def main(pairs, src, base, out, *names):
    Path(out).mkdir(parents=True, exist_ok=True); names = [n.split("=", 1) for n in names]
    for n, adapter in names:
        if not Path(out, f"{n}.json").exists(): subprocess.run([sys.executable, *(["-X", "utf8"]), __file__, "--read", pairs, src, base, adapter, str(Path(out, f"{n}.json"))], check=True)
    rows = [json.loads(l) for l in Path(pairs).read_text(encoding="utf-8").splitlines()]; got = {n: {int(k): v for k, v in json.loads(Path(out, f"{n}.json").read_text()).items()} for n, _ in names}; by = defaultdict(list)
    for i, r in enumerate(rows): by["all"].append(i); by[f"set {r.get('set')}"].append(i); t = r.get("tokens", 0); by["to 512 tokens" if t <= 512 else "512 to 1,024" if t <= 1024 else "1,024 to 2,048"].append(i)
    for k, ids in by.items():
        yes, no = ([i for i in ids if rows[i]["y"] == y] for y in (1, 0))
        if yes and no: print(f"{k:18s} {len(yes):5d} to give, {len(no):5d} not |", " | ".join(f"{n}: AUC {auc([g[i] for i in yes], [g[i] for i in no]):.4f}, missed {sum(g[i] <= 0 for i in yes)}, over {sum(g[i] > 0 for i in no)}" for n, g in got.items()))


if __name__ == "__main__": read(*sys.argv[2:]) if sys.argv[1] == "--read" else main(*sys.argv[1:])
