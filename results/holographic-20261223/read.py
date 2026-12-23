"""The cross16 reader (benchmarks/shared_reader.py, same model, prompt and scoring) on rows it has not read: the INT8 wide pool of 2026-12-20 as it was shown and filled to five, and holographic.
    python read.py wide                                          receipts for the wide pool, from training/runs/sidecar-20261220/work/int8
    python read.py ask <locomo10.json> <cache.jsonl> <mode,...> [how many]     QWEN_BASE_URL and QWEN_API_KEY; PYTHONPATH=src;benchmarks"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]


def wide():
    for i in range(10):
        got = json.loads((ROOT / f"training/runs/sidecar-20261220/work/int8/locomo-{i}.json").read_text(encoding="utf-8")); like = json.loads((ROOT / f"results/locomo-dated-{i}-hindsight-local.json").read_text(encoding="utf-8"))["rows"]
        bare = lambda x: x.split("|")[1]
        for mode, shown in (("wide-int8", lambda v: [bare(x) for x in v["shown"]]), ("wide-int8-five", lambda v: [bare(x) for x, _ in sorted(v["read"], key=lambda t: -t[1])[:5]])):
            rows = [dict(qid=r["qid"], gold=r["gold"], category=r["category"], shown=shown(got[f"{i}/{r['qid']}"])) for r in like]
            (HERE / f"locomo-dated-{i}-{mode}.json").write_text(json.dumps(dict(mode=mode, index=i, rows=rows)), encoding="utf-8", newline="\n")


def ask(data, cache, modes, most=None):
    import shared_reader as sr
    sr.use_cross16("mem0"); sr.retrieved = lambda name, mode: HERE / name; cache = Path(cache)
    work = list(sr.locomo_jobs(sr.source(data), modes.split(","))); have = {(x := json.loads(l)).pop("key"): x for l in cache.read_text(encoding="utf-8").splitlines()} if cache.exists() else {}
    todo = list({sr.key(p): p for *_, p, _ in work if sr.key(p) not in have}.items())[:int(most) if most else None]; print(len(work), "answers wanted,", len(todo), "requests", flush=True); failed = []
    with ThreadPoolExecutor(32) as pool, cache.open("a", encoding="utf-8") as f:
        def one(kp):
            try: return kp[0], sr.answer(kp[1])
            except RuntimeError as e: failed.append(str(e)[:3]); return kp[0], None  # the status only
        for k, r in pool.map(one, todo):
            if r: have[k] = r; f.write(json.dumps(dict(key=k, **r)) + "\n")
    used = [have[k]["usage"] for k, _ in todo if k in have]; print("answered", len(used), "failed", failed[:3], "| tokens in", sum(u["prompt_tokens"] for u in used), "out", sum(u["completion_tokens"] for u in used))
    if most or any(sr.key(p) not in have for *_, p, _ in work): return
    for mode in modes.split(","):
        rows = [(have[sr.key(p)], g) for n, _, p, g in work if n.endswith("-" + mode) and n[len("locomo-0-"):] == mode]; f1 = [sr.score(r["answer"], g) for r, g in rows if g is not None]; hard = [r["answer"].strip().upper().rstrip(".!") == "UNKNOWN" for r, g in rows if g is None]
        print(f"{mode}: F1 {100 * sum(f1) / len(f1):.2f} on {len(f1)} | refused {sum(hard)}/{len(hard)}")


if __name__ == "__main__": wide() if sys.argv[1] == "wide" else ask(*sys.argv[2:])
