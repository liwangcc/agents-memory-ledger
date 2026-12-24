"""What a second look says of every fact a message was given: each message once through the product, then each fact given read again behind the text before it.

    python record.py <sets.json of play.py> <src dir> <bge-m3 dir> <instinct-2b dir> <adapter.safetensors> <out.jsonl> <set> [part of parts, as 0/2]

One line a message: {id, store, given, degraded, alone: [[way, fact, rank, words, logit], ...], behind: [[fact, rank, words, logit], ...]}. way: whole, piece
(a sentence), two (in a row), after (behind the text before, as the product itself reads its closest two); behind: every fact given, read so."""
import json, os, sys, tempfile, threading, time
from contextlib import closing
from datetime import date
from pathlib import Path


def run(sets, src, bge, base, adapter, out, which, part="0/1"):
    work = Path(tempfile.mkdtemp())
    os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                      SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
    sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
    import managed_server as server
    server.load_model(); server.load_judge(); assert server.STATE["judge"] and server.STATE["one_pass"]
    from agents_memory_ledger import config, core, sidecar, when
    from agents_memory_ledger.core import Memory
    from agents_memory_ledger.engine.semantic import said_before
    day, dated = [None], when.dated; core.when.dated = lambda text: dated(text, day[0]); start, asked = time.time(), 0; k, n = map(int, part.split("/")); seen = {}
    message_of, one_of = server.judge_message, server.rank_and_judge

    def message(query, ids, k, min_trust, pieces=(), pairs=0, joined=(), *more, **named):
        rows, total, beside = message_of(query, ids, k, min_trust, pieces, pairs, joined, *more, **named); seen["query"] = query
        seen["alone"] = [("whole", query, r) for r in rows if "strict" in r] + [("piece", pieces[r["query"]], r) for r in beside.get("pieces", ())] + [("two", joined[r["query"]][0], r) for r in beside.get("joined", ())] + [("after", query, r) for r in beside.get("after", ())]
        return rows, total, beside

    def one(query, ids, k, min_trust, reading="strict", **more):
        rows, total = one_of(query, ids, k, min_trust, reading, **more)
        if reading == "strict" and k and "alone" not in seen: seen.update(query=query, alone=[("whole", query, r) for r in rows if "strict" in r])
        return rows, total

    server.judge_message, server.rank_and_judge = message, one
    done = {json.loads(l)["id"] for l in Path(out).read_text(encoding="utf-8").splitlines()} if Path(out).exists() else set()
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http, open(out, "a", encoding="utf-8", newline="\n") as log:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        for store in json.loads(Path(sets).read_text(encoding="utf-8"))[which][k::n]:
            if all(m["id"] in done for m in store["messages"]): continue
            with tempfile.TemporaryDirectory(prefix="doubt-") as tmp:
                root = Path(tmp); s = config.engine_settings(config.load(root, {})); s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=60000)
                with closing(Memory(root, s, mapped_facts=False)) as mem:
                    provider = mem.provider; sys.modules[type(provider).__mro__[1].__module__]._JUDGE_TIMEOUT = 60.0
                    server.DB = Path(provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}
                    for name, (title, text, keywords) in store["facts"].items():
                        a = mem.call("fact_store", dict(action="add", title=title, content=text, keywords=keywords, origin="said"))
                        if a.get("status") == "added": names[a["fact_id"]] = name
                    server.sync(); held = {r["fact_id"]: dict(r) for r in provider.store.read("SELECT fact_id, content, tags, trust_score FROM facts")}
                    words = lambda text, i: int(bool(provider._retriever.relevant(text, [held[i]], provider._min_coverage)))
                    for m in store["messages"]:
                        if m["id"] in done: continue
                        day[0] = date.fromisoformat(m["today"]) if m.get("today") else None; seen.clear(); before = said_before.kept(m["before"]); behind = []
                        got = mem.recall(m["text"], agent="bench", session_id=m.get("session") or m["id"], source="person", before=m["before"]); ids = list(got["fact_ids"])
                        if ids and before and "query" in seen:
                            both, facts = f"{before}\n{seen['query']}", server.read_facts(); by = {f["fact_id"]: f for f in facts}
                            with server.LOCK:
                                cos = server._cosines(server._vectors([both])[0], facts, 0.0); order = sorted(cos, key=cos.get, reverse=True); logits = server._judge_whole([server._pair(both, by[i]) for i in ids])
                            behind = [[names[i], order.index(i), words(seen["query"], i), round(s, 3)] for i, s in zip(ids, logits)]
                        asked += 1; log.write(json.dumps(dict(id=m["id"], store=store["store"], given=[names[i] for i in ids], degraded=(got.get("degraded_reason") or "yes") if got["degraded"] else "", behind=behind,
                                                              alone=[[way, names[r["fact_id"]], r["rank"], words(text, r["fact_id"]), round(r["strict"], 3)] for way, text, r in seen.get("alone", ())])) + "\n")
                    log.flush()
            print(which, store["store"], len(names), "facts |", asked, "messages |", round(time.time() - start), "s", flush=True)
        http.shutdown()
    os._exit(0)


if __name__ == "__main__": run(*sys.argv[1:])
