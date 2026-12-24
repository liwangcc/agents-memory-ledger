"""Where the time of an automatic recall goes, on this machine: the product with its sidecar's server in this process, every part timed.
    python where.py <push-sets.json> <src dir> <bge-m3 dir> <instinct-2b dir> <adapter.safetensors> <out.json> [messages a kind]
Needs a Python with torch. The parts are medians over GPT's held-out messages, alone and long, in milliseconds; they are nested as printed."""
import collections, json, os, statistics, sys, tempfile, threading, time
from contextlib import closing
from pathlib import Path

sets, src, bge, base, adapter, out, *more = sys.argv[1:]; each = int(more[0]) if more else 40
work = Path(tempfile.mkdtemp())
os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG=str(work / "log"),
                  SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
import managed_server as server
server.load_model(); server.load_judge(); assert server.STATE["judge"] and server.STATE["one_pass"]; server.release()
from agents_memory_ledger import config, sidecar
from agents_memory_ledger.core import Memory

spent, notes = collections.defaultdict(float), collections.defaultdict(list)


def timed(name, f, note=None):
    def run(*a, **k):
        t = time.perf_counter()
        try: return f(*a, **k)
        finally:
            spent[name] += (time.perf_counter() - t) * 1000
            if note: notes[name].append(note(*a, **k))
    return run


server.release = timed("sidecar: release after a request", server.release)
server._judge_whole = timed("sidecar: the judge reads", server._judge_whole, lambda texts: len(texts))
server.read_facts = timed("sidecar: facts from the file", server.read_facts); server.current_vector = timed("sidecar: is each vector current", server.current_vector)
server.sync = timed("sidecar: /sync", server.sync); server.rank_and_judge = timed("sidecar: /judge", server.rank_and_judge); server.score_ids = timed("sidecar: /judge for the second hop", server.score_ids); server.judge_pieces = timed("sidecar: /pieces", server.judge_pieces)
model = server.STATE["model"]; model.encode = timed("sidecar: the message as a vector", model.encode, lambda texts, **k: len(texts))
opened = sidecar._open; sidecar._open = timed("connection and /health", opened)
with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
    threading.Thread(target=http.serve_forever, daemon=True).start(); store = json.loads(Path(sets).read_text(encoding="utf-8"))["dev"][0]
    with tempfile.TemporaryDirectory(prefix="where-") as tmp:
        root = Path(tmp); s = config.engine_settings(config.load(root, {})); s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=20000)
        print("second hop", s.get("semantic_two_hop"), flush=True)
        with closing(Memory(root, s, mapped_facts=False)) as mem:
            server.DB = Path(mem.provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={})
            for name, (title, text) in store["facts"].items(): mem.call("fact_store", dict(action="add", title=title, content=text, keywords=[], origin="said"))
            server.sync(); ask = mem.provider.transport

            def request(route, body, timeout):
                name = "/judge for the second hop" if route == "/judge" and body.get("scores_only") else route
                return timed(f"request {name}", ask)(route, body, timeout)
            mem.provider.transport = request
            real = mem._ask; mem._ask = lambda route, body, timeout: timed(f"request {route}", real)(route, body, timeout)
            asked = {k: [m for m in store["messages"] if (m[1] == "clean") == (k == "alone")] for k in ("alone", "long")}; rows = []
            for m in asked["alone"][5:11] + asked["long"][5:11]: mem.recall(m[2], agent="bench", session_id=f"warm {m[0]}", source="person")
            for kind, messages in asked.items():
                for m in messages[::max(1, len(messages) // each)][:each]:
                    spent.clear(); notes.clear(); t = time.perf_counter(); got = mem.recall(m[2], agent="bench", session_id=m[0], source="person"); total = (time.perf_counter() - t) * 1000
                    assert not got["degraded"], got["degraded_reason"]; rows.append(dict(id=m[0], kind=kind, chars=len(m[2]), given=len(got["fact_ids"]), total=total, parts=dict(spent), notes={k: list(v) for k, v in notes.items()}))
    http.shutdown()
Path(out).write_text(json.dumps(rows), encoding="utf-8")
for kind in ("alone", "long"):
    some = [r for r in rows if r["kind"] == kind]; mid = lambda f: statistics.median(f(r) for r in some); print(f"== {kind}: {len(some)} messages, median {mid(lambda r: r['total']):.0f} ms, mean {statistics.mean(r['total'] for r in some):.0f}; with a fact given {sum(bool(r['given']) for r in some)}")
    requests = sum(statistics.mean(r["parts"].get(p, 0) for r in some) for p in {p for r in some for p in r["parts"] if p.startswith("request")}); print(f"   the engine, outside the requests: mean {statistics.mean(r['total'] for r in some) - requests:.0f}")
    for p in sorted({p for r in some for p in r["parts"]}): print(f"   {p:40s} mean {statistics.mean(r['parts'].get(p, 0) for r in some):6.1f}  median where it ran {statistics.median([r['parts'][p] for r in some if p in r['parts']]):6.1f}  ran for {sum(p in r['parts'] for r in some)}")
    print("   pairs a reading", collections.Counter(tuple(r["notes"].get("sidecar: the judge reads", ())) for r in some).most_common(6))
os._exit(0)
