"""The product itself on ways.py's sets: every message recalled without and then with the agent's reply it answers.
    python product.py run <sets.json> <src dir> <bge-m3 dir> <instinct-2b dir> <adapter.safetensors> <out.jsonl> <set> [every]
    python product.py report <sets.json> <out.jsonl> ...        counts only"""
import json, os, statistics, sys, tempfile, threading, time
from contextlib import closing
from datetime import date
from pathlib import Path


def run(sets, src, bge, base, adapter, out, which, every="1"):
    work = Path(tempfile.mkdtemp())
    os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                      SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
    sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
    import managed_server as server
    server.load_model(); server.load_judge(); assert server.STATE["judge"] and server.STATE["one_pass"]
    from agents_memory_ledger import config, core, sidecar, when
    from agents_memory_ledger.core import Memory
    start, asked, day, dated = time.time(), 0, [None], when.dated; core.when.dated = lambda text: dated(text, day[0])
    done = {json.loads(l)["id"] for l in Path(out).read_text(encoding="utf-8").splitlines()} if Path(out).exists() else set()
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http, open(out, "a", encoding="utf-8", newline="\n") as log:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        for store in json.loads(Path(sets).read_text(encoding="utf-8"))[which]:
            todo = [m for m in store["messages"][::int(every)] if m["id"] not in done]
            if not todo: continue
            with tempfile.TemporaryDirectory(prefix="said-") as tmp:
                root = Path(tmp); s = config.engine_settings(config.load(root, {})); s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=60000)
                with closing(Memory(root, s, mapped_facts=False)) as mem:
                    sys.modules[type(mem.provider).__mro__[1].__module__]._JUDGE_TIMEOUT = 60.0
                    server.DB = Path(mem.provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}
                    for name, (title, text, *keywords) in store["facts"].items():
                        a = mem.call("fact_store", dict(action="add", title=title, content=text, keywords=(keywords or [[]])[0], origin="said"))
                        if a.get("status") == "added": names[a["fact_id"]] = name
                    server.sync()
                    for m in todo:
                        day[0] = date.fromisoformat(m["today"]) if m.get("today") else None; row = dict(id=m["id"], store=store["store"], kind=m.get("kind", ""))
                        for n, (key, reply) in enumerate((("alone", ""), ("after", m["before"]))):
                            t = time.perf_counter(); got = mem.recall(m["text"], agent="bench", session_id=f"{n}/{m['id']}", source="person", before=reply); row[key] = [names[i] for i in got["fact_ids"]]; row[key + "_ms"] = round((time.perf_counter() - t) * 1000, 1); row["degraded"] = row.get("degraded") or (got.get("degraded_reason") if got["degraded"] else "")
                        log.write(json.dumps(row) + "\n"); asked += 1
                    log.flush()
            print(which, store["store"], len(names), "facts |", asked, "messages", round(time.time() - start), "s", flush=True)
        http.shutdown()
    os._exit(0)


def report(sets, *paths):
    from rules import interval
    messages = {m["id"]: m for v in json.loads(Path(sets).read_text(encoding="utf-8")).values() for s in v for m in s["messages"]}; need = {i: {f for f, k in m["labels"].items() if k in ("yes", "ctx")} if "labels" in m else set(m["right"]) for i, m in messages.items()}
    for p in paths:
        rows = [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines()]; late = sum(bool(r["degraded"]) for r in rows); rows = [r for r in rows if not r["degraded"]]; stores = list(dict.fromkeys(r["store"] for r in rows))
        for s in ([None] if len(stores) == 1 else [*stores, None]):
            some = [r for r in rows if s in (None, r["store"])]; right = [[len(set(r[k]) & need[r["id"]]) for r in some] for k in ("alone", "after")]; wrong = [[len(set(r[k]) - need[r["id"]]) for r in some] for k in ("alone", "after")]; g = [r["id"].rsplit("/", 1)[0] for r in some]
            print(f"{Path(p).stem} {s or 'all'}: {len(some)} messages ({late} degraded), {sum(len(need[r['id']]) for r in some)} needed | right {sum(right[0])} -> {sum(right[1])} {interval([b - a for a, b in zip(*right)], g)}, wrong {sum(wrong[0])} -> {sum(wrong[1])} {interval([b - a for a, b in zip(*wrong)], g)} | a fact lost {sum(bool(set(r['alone']) - set(r['after'])) for r in some)} | median {statistics.median(r['alone_ms'] for r in some):.0f} -> {statistics.median(r['after_ms'] for r in some):.0f} ms")


if __name__ == "__main__": dict(run=run, report=report)[sys.argv[1]](*sys.argv[2:])
