"""Explicit wide recall through the product on small stores, recorded so that every depth can be tried offline: public libraries thinned to a
few facts, the evidence of ten questions kept. Everything of the store is read; what the base's block and words brought is noted.
    python record_wide.py <sets.json> <src dir> <bge-m3 dir> <instinct-2b dir> <adapter.safetensors> <out.jsonl> <set> <facts a store> <stores a library>"""
import json, os, random, sys, tempfile, threading, time
from contextlib import closing
from pathlib import Path

sets, src, bge, base, adapter, out, which, size, times = sys.argv[1:]; size, times = int(size), int(times)
work = Path(tempfile.mkdtemp())
os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                  SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
import managed_server as server
server.load_model(); server.load_judge(); server.wide_judge.load(server.STATE, None, "instinct-2b-int8", True, lambda *a: print("wide judge:", *a))
assert server.STATE["wide_profile"] and server.STATE.get("one_pass"), "the wide judge or the one-pass reader is missing"
from agents_memory_ledger import config, sidecar
from agents_memory_ledger.core import Memory
from agents_memory_ledger.engine.semantic import wide_recall

wide_recall.DENSE_MIN = wide_recall.DENSE_MAX = 60; rng, start, asked = random.Random(size), time.time(), 0
with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http, open(out, "w", encoding="utf-8", newline="\n") as log:
    threading.Thread(target=http.serve_forever, daemon=True).start()
    for store in json.loads(Path(sets).read_text(encoding="utf-8"))[which]:
        left = [q for q in store["questions"] if q["gold"] and len(q["gold"]) <= 4]; rng.shuffle(left)
        for part in range(times):
            mine, left = left[:10], left[10:]; keep = {g for q in mine for g in q["gold"]}
            if len(mine) < 10: break
            rest = [f for f in store["facts"] if f not in keep]; keep |= set(rng.sample(rest, max(0, size - len(keep)))); none = [q for q in store["questions"] if not q["gold"]]; mine += rng.sample(none, min(3, len(none)))
            with tempfile.TemporaryDirectory(prefix="wide-") as tmp:
                root = Path(tmp); s = config.engine_settings(config.load(root, {}))
                s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_wide=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=20000, semantic_two_hop=False)
                with closing(Memory(root, s, mapped_facts=False)) as mem:
                    server.DB = Path(mem.provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}
                    for name in sorted(keep, key=list(store["facts"]).index):
                        a = mem.call("fact_store", dict(action="add", title=store["facts"][name][:40], content=store["facts"][name], keywords=[], origin="said"))
                        if a.get("status") == "added": names[a["fact_id"]] = name
                    server.sync(); seen = {}; ask, rank = mem.provider._wide_scores, server.rank_and_judge

                    def scores(query, ids, depth, health):
                        rows = ask(query, ids, depth, health); seen.update(ids=[names[i] for i in ids], read={names[r["fact_id"]]: round(r["strict"], 4) for r in rows}); return rows
                    mem.provider._wide_scores = scores
                    for q in mine:
                        seen.clear(); got = mem.recall(q["q"], agent="bench", session_id=q["key"], source="explicit"); v = server.STATE["model"].encode([q["q"]], normalize_embeddings=True, show_progress_bar=False)[0]
                        near = sorted(names, key=lambda i: -float(server.STATE["vecs"][i] @ v)) if len(server.STATE["vecs"]) >= len(names) else []
                        log.write(json.dumps(dict(id=q["key"], store=f"{store['store']}/{part}", yes=q["gold"], facts=len(names), degraded=got.get("degraded_reason") if got["degraded"] else "", order=[names[i] for i in near], shown=[names[i] for i in got["fact_ids"]], **seen), ensure_ascii=False) + "\n"); asked += 1
                    log.flush()
        print(which, store["store"], "|", asked, "questions", round(time.time() - start), "s", flush=True)
    http.shutdown()
os._exit(0)
