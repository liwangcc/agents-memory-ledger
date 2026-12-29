"""What the standalone check takes back, paired: each message through the product with it, and again without it where it took something.

    python gate.py <src dir> <bge-m3> <instinct-2b> <adapter> <out.jsonl> <sets.json>:<set>[:part/parts[:every]] ...

A line a message and way (way: "reply" with the text before it, "alone" without): on, off = facts given with and without the check;
ONLY=<only.json of pick.py> plays the messages it names, ALONE=1 only the way without a reply; what <out.jsonl> has is not played again. weak = [[fact, logit]] it asked about, score = the bare base's reading of the message, back = what it took, ms = its request."""
import json, os, sys, tempfile, threading, time
from contextlib import closing
from datetime import date
from pathlib import Path

src, bge, base, adapter, out, *wanted = sys.argv[1:]
work = Path(tempfile.mkdtemp())
os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                  SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
import managed_server as server
server.load_model(); server.load_judge(); assert server.STATE["judge"] and server.STATE["one_pass"]
assert server.standalone.health(server.STATE, server.PROFILE)["standalone"], "no standalone check here"
from agents_memory_ledger import config, core, sidecar, when
from agents_memory_ledger.core import Memory
from agents_memory_ledger.engine.semantic import standalone

day, dated = [None], when.dated
core.when.dated = lambda text: dated(text, day[0])
real, seen, on = standalone.doubted, {}, [True]
only = {k: set(v) for k, v in json.loads(Path(os.environ["ONLY"]).read_text(encoding="utf-8")).items()} if os.environ.get("ONLY") else None


def doubted(provider, query, weakly, read, near, identity, health, seconds):
    if not on[0]:
        return set()
    held = getattr(provider._turn, "before", None)
    ask = provider.transport or provider._request

    def transport(route, body, seconds):
        t = time.perf_counter(); answer = ask(route, body, seconds)
        if route == "/standalone":
            seen.update(ms=round((time.perf_counter() - t) * 1000, 1), score=answer.get("score"), behind=answer.get("facts"))
        return answer

    kept, provider.transport = provider.transport, transport
    try:
        back = real(provider, query, weakly, read, near, identity, health, seconds)
    finally:
        provider.transport = kept
    if "score" in seen or getattr(provider._turn, "message", ""):
        seen.update(weak=[[i, read.get(i)] for i in weakly()], back=sorted(back), near=near if held else None)
    return back


standalone.doubted = doubted
start, asked = time.time(), 0
done = {(r["set"], r["id"], r["way"]) for r in map(json.loads, Path(out).read_text(encoding="utf-8").splitlines())} if Path(out).exists() else set()
with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http, open(out, "a", encoding="utf-8", newline="\n") as log:
    threading.Thread(target=http.serve_forever, daemon=True).start()
    for spec in wanted:
        given = spec.split(":"); path, which, part, every = given + ["0/1", "1"][len(given) - 2:]
        k, n = map(int, part.split("/"))
        for store in json.loads(Path(path).read_text(encoding="utf-8"))[which][k::n]:
            if only is not None and not any(m["id"] in only[which] for m in store["messages"]): continue
            with tempfile.TemporaryDirectory(prefix="gate-") as tmp:
                root = Path(tmp); s = config.engine_settings(config.load(root, {}))
                s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=60000)
                with closing(Memory(root, s, mapped_facts=False)) as mem:
                    sys.modules[type(mem.provider).__mro__[1].__module__]._JUDGE_TIMEOUT = 60.0
                    server.DB = Path(mem.provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"
                    server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}
                    for name, (title, text, *keywords) in store["facts"].items():
                        a = mem.call("fact_store", dict(action="add", title=title, content=text, keywords=(keywords or [[]])[0], origin="said"))
                        if a.get("status") == "added": names[a["fact_id"]] = name
                    server.sync(); hasattr(server, "named_index") and server.named_index().hits(server.read_facts(), ())  # as the service's background thread does
                    for m in [m for m in store["messages"][::int(every)] if only is None or m["id"] in only[which]]:
                        day[0] = date.fromisoformat(m["today"]) if m.get("today") else None
                        for way, before in ([("alone", "")] + ([("reply", m["before"])] if m.get("before") and not os.environ.get("ALONE") else [])):
                            if (which, m["id"], way) in done: continue
                            talk = m.get("session")

                            def give(checked):
                                on[0] = checked; seen.clear()
                                got = mem.recall(m["text"], agent="bench", session_id=f"{way}/{checked}/{talk or m['id']}", source="person", before=before)
                                return [names[i] for i in got["fact_ids"]], (got.get("degraded_reason") or "yes") if got["degraded"] else ""

                            got_on, late = give(True); told = dict(seen)
                            row = dict(set=which, id=m["id"], store=store["store"], way=way, on=got_on, late=late, score=told.get("score"), ms=told.get("ms"), near=told.get("near"),
                                       weak=[[names[i], x] for i, x in told.get("weak", ())], back=[names[i] for i in told.get("back", ())])
                            if talk or told.get("back"):
                                row["off"], other = give(False); row["late"] = late or other
                            else:
                                row["off"] = got_on
                            log.write(json.dumps(row, ensure_ascii=False) + "\n"); asked += 1
                    log.flush()
        print(spec, asked, "recalls", round(time.time() - start), "s", flush=True)
    http.shutdown()
os._exit(0)
