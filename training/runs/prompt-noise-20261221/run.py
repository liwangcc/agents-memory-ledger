"""WSL. Noisy user messages through the product's own recall, on a store built here: retrieval, judge and layout.

    run.py <dev|test> <push|asked|product|speed> [groups]    -> work/<set>-<mode>.jsonl, one line a query, resumes where it stopped

product: whole messages of more than one sentence, and pasted logs, through the shipped code that cuts them itself.
push: a message before a turn (/judge, INT8 with the shipped adapter). asked: a recall the model asked for (/wide,
the same model with the adapter off). dev: gpt + gpt-3, 200 facts groups; test: gpt-2 + gpt-4, 800. The two-hop step
is off so that report.py can redo the layout at any threshold. See run.sh.
"""
from contextlib import closing
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import threading
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NEW = ROOT / "training/recall/new-20261218"
sys.path[:0] = [str(HERE), str(HERE.parent / "sidecar-20261220")]
from rules import ways  # noqa: E402

FILES = {"dev": ("gpt", "gpt-3"), "test": ("gpt-2", "gpt-4")}
NOISE = ("particle", "filler", "request", "long", "over500")
ASKED = ("whole", "both off", "whole + sentences", "both off + its sentences")  # asked reads 50 facts a query
TESTED = ("whole", "particles off", "whole + sentences", "both off + its sentences")  # what PLAN.md compares


def groups(which):
    return [dict(r, id=f"{name}/{r['id']}") for name in FILES[which]
            for r in map(json.loads, filter(str.strip, (NEW / f"{name}.jsonl").read_text(encoding="utf-8-sig").splitlines()))]


def fill(frame, q):
    after = frame.split("{Q}")[1]
    if after and not after[0].isspace():
        q = q.rstrip("。.？?！!；; ")
    return frame.replace("{Q}", q)


def messages(which, size):
    """[(group id, side, noise, message)]: the two questions of a group get the same frames."""
    frames = json.loads((HERE / f"frames-{which}.json").read_text(encoding="utf-8"))
    rng = random.Random(20261221)
    picked = []
    for name in FILES[which]:
        picked += rng.sample([r for r in groups(which) if r["id"].startswith(name + "/") and r["kind"] != "twohop"], size // 2)
    out = []
    for r in picked:
        lang = "zh" if re.search("[\u4e00-\u9fff]", r["yes"]) else "en"
        chosen = {kind: rng.choice(frames[lang][kind]) for kind in NOISE}
        for side in ("yes", "no"):
            out.append((r["id"], side, "clean", r[side].strip()))
            out += [(r["id"], side, kind, fill(frame, r[side].strip())) for kind, frame in chosen.items()]
    return out


def pasted(which, size):
    """Questions after, before or inside 3,000 to 30,000 characters of log or code: for the time they take."""
    source = (ROOT / "src/agents_memory_ledger/core.py").read_text(encoding="utf-8")
    log = "\n".join(f"2026-12-{n % 28 + 1:02} 10:{n % 60:02}:07 worker {n * 37 % 101} retried batch {n}, queue at {n * 53 % 997}" for n in range(600))
    asks = [m for *_, side, kind, m in messages(which, size) if side == "yes" and kind == "clean"][:10]
    return [t for n in (3000, 10000, 30000) for q in asks for t in (f"{log[:n]}\n{q}", f"{q}\n```python\n{source[:n]}\n```")]


def main(which, mode, size=100):
    import bench
    bench.BGE = Path(os.environ.get("NOISE_BGE") or bench.BGE)  # another machine keeps its models elsewhere
    bench.I2B = Path(os.environ.get("NOISE_I2B") or bench.I2B)
    out = HERE / "work" / f"{which}-{mode}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = {json.loads(line)["q"] for line in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    queries = list(dict.fromkeys(q for *_, m in messages(which, int(size)) for way, qs in ways(m).items()
                                 if way in (ASKED if mode == "asked" else TESTED if which == "test" else ways("x")) for q in qs))
    if mode in ("product", "speed"):
        queries = [m for *_, kind, m in messages(which, int(size)) if kind in ("request", "long", "over500")] + pasted(which, int(size))
    if mode == "speed":
        queries = queries[2::7]  # a sample of every kind, for the time on the machine it is meant for
    print(which, mode, len(queries), "queries,", len(done), "done", flush=True)
    with tempfile.TemporaryDirectory(prefix="prompt-noise-") as tmp:
        work = Path(tmp)
        server = bench.load_server("int8", work)
        from agents_memory_ledger import config, sidecar
        from agents_memory_ledger.core import Memory
        from agents_memory_ledger.engine.semantic import judged_recall, wide_recall
        with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
            url = f"http://127.0.0.1:{http.server_port}"
            threading.Thread(target=http.serve_forever, daemon=True).start()
            root = work / "store"
            root.mkdir()
            settings = config.engine_settings(config.load(root, {}))
            settings.update(semantic_enabled=True, semantic_url=url, semantic_judge=True, semantic_judge_model=server.JUDGE,
                            semantic_timeout_ms=5000, semantic_wide=True, semantic_wide_hs=False, semantic_two_hop=False)
            with closing(Memory(root, settings, mapped_facts=False)) as mem:
                server.DB = Path(mem.provider.store.db_path).resolve()
                server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"
                server.CACHE.mkdir()
                server.STATE.update(vecs={}, hashes={})
                keys, refused = {}, 0
                for r in groups(which):
                    for field in ("fact", "bridge", "other"):
                        if r.get(field):
                            reply = mem.call("fact_store", dict(action="add", title=f"{r['id']} {field}", content=r[field],
                                                                keywords=[], origin="said"))
                            if reply.get("status") == "added":
                                keys[reply["fact_id"]] = f"{r['id']}/{field}"
                            else:
                                refused += 1
                records, _, pending = server.sync()
                assert not pending and len(records) == len(keys)
                print("store", len(keys), "facts; refused", refused, flush=True)
                for i in range(3):
                    mem.recall("warm up the judge before timing", agent="bench", session_id=f"warm{i}", source="explicit")
                push, asked, seen = judged_recall.decide, wide_recall.decide, []

                def on_push(facts, base, words, ask, tau, cap, addable, *a, **k):
                    got = push(facts, base, words, ask, tau, cap, addable, *a, **k)
                    seen.append(dict(ask=ask, tau=tau, cap=cap, facts=[
                        dict(f=keys[f["fact_id"]], s=f["strict"], rank=f.get("rank"), cos=f.get("cos"), base=f["fact_id"] in base,
                             words=f["fact_id"] in words, ok=f["fact_id"] in base or addable(f["fact_id"]))
                        for f in facts if "strict" in f]))
                    return got

                def on_asked(rows, addable, *rule):
                    got = asked(rows, addable, *rule)
                    seen.append(dict(rule=rule, facts=[dict(f=keys[f["fact_id"]], s=f["strict"], ok=addable(f["fact_id"]))
                                                       for f in rows]))
                    return got

                with (patch.object(judged_recall, "decide", on_push), patch.object(wide_recall, "decide", on_asked),
                      out.open("a", encoding="utf-8", newline="\n") as stream):
                    tick = time.monotonic()
                    for n, q in enumerate([q for q in queries if q not in done], 1):
                        seen.clear()
                        start = time.perf_counter()
                        got = mem.recall(q, agent="bench", session_id=f"s{n}", source="explicit" if mode == "asked" else "person")
                        took = round((time.perf_counter() - start) * 1000)
                        assert not got["degraded"] and len(seen) <= 1, (n, got.get("degraded_reason"), len(seen))
                        stream.write(json.dumps(dict(q=q, ms=took, shown=[keys[i] for i in got["fact_ids"]],
                                                     read=seen[0] if seen else None), ensure_ascii=False) + "\n")
                        stream.flush()  # the GPU driver failed twice on 2026-12-21: a restart goes on from here
                        if n % 200 == 0:
                            print(n, round(time.monotonic() - tick), "s", flush=True)
            http.shutdown()
    print("finished", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
