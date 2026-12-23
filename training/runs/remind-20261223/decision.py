"""Alibaba's decision-model on K-A7, for comparison only: the question and the sentence splitter the product used before it was retired
(46bc166~1, unpacked beside). Prints counts; the address and the key come from the environment and are never printed.
    python decision.py <old src folder> <K-A7.json> <out.json> [how many messages]"""
import collections, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
MOST, AT_ONCE = 2500, 24


def main(src, questions, out, most=None):
    sys.path.insert(0, src); from agents_memory_ledger import deciding, keeping
    deciding._SECONDS = 30.0
    if not (os.environ.get("QWEN_BASE_URL") and os.environ.get("QWEN_API_KEY")): raise SystemExit("STOP: QWEN_BASE_URL and QWEN_API_KEY are not set")
    asked = deciding.Decider(os.environ["QWEN_BASE_URL"], "decision-model", os.environ["QWEN_API_KEY"]); out = Path(out)
    rows = json.loads(Path(questions).read_text(encoding="utf-8")); rows = rows[:int(most)] if most else rows
    texts = {r["ref"]: [keeping.written(r["text"]), *keeping.pieces(r["text"])] for r in rows}  # the whole message first, then its sentences
    todo = list(dict.fromkeys(t for v in texts.values() for t in v if t)); done = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    ids = {t: f"{r}/{n}" for r, v in texts.items() for n, t in enumerate(v)}; left = [t for t in todo if ids[t] not in done]
    if len(left) > MOST: raise SystemExit(f"STOP: {len(left)} questions, more than {MOST}")
    failed, lock, stop, start = collections.Counter(), threading.Lock(), threading.Event(), time.monotonic()

    def ask(t):
        for wait in (0, 2, 6):
            if stop.wait(wait): return
            began = time.monotonic()
            try: p = asked._yes(t)
            except deciding._FAILED as e:
                with lock: failed[getattr(e, "code", type(e).__name__)] += 1  # the kind only: the message may name the host
                if getattr(e, "code", 0) in (400, 401, 402, 403, 404): stop.set(); return
            else:
                with lock: done[ids[t]] = p; took.append(time.monotonic() - began)
                return
    took = []
    with ThreadPoolExecutor(AT_ONCE) as pool: list(pool.map(ask, left))
    out.write_text(json.dumps(done), encoding="utf-8"); took.sort()
    print(len(rows), "messages,", len(todo), "questions,", len(done), "answered,", f"{time.monotonic() - start:.0f} s, one takes {took[len(took) // 2]:.2f} s" if took else "none answered", "| failures", dict(failed))
    if most or len(done) < len(todo): return
    where = {}
    for r, v in texts.items(): where[r] = [done[ids[t]] for t in v if t] or [0.0]
    for name, score in (("sentence by sentence", {r: max(p[1:] or p) for r, p in where.items()}), ("whole message", {r: p[0] for r, p in where.items()})):
        y = [r["ref"] for r in rows if r["y"]]; n = [r["ref"] for r in rows if not r["y"]]
        auc = sum((score[a] > score[b]) + .5 * (score[a] == score[b]) for a in y for b in n) / len(y) / len(n); print(f"{name}: AUC {auc:.3f}")
        for bar in (.3, .4, .5, .6, .7, .8, .9): print(f"    from {bar}: hits {sum(score[r] >= bar for r in y)}/{len(y)} false {sum(score[r] >= bar for r in n)}/{len(n)}")


if __name__ == "__main__": main(*sys.argv[1:])
