"""scoop-20261229/record.py, and in each line what the deeper look read: its pool, the facts found behind the reply alone (more) and the best reading of each fact (best).
Each message through the product of one source tree, then the turn's first tool, one that brings nothing by itself (ls): what the message was given, and what the deeper look handed over with the tool's result.

    python record.py <src dir> <bge-m3> <instinct-2b> <adapter> <out dir> <only.json> <sets.json>:<set>[:part/parts] ...

A line a message in <out dir>/<set>.jsonl: {id, store, given, ms, degraded, deeper: [facts], ready: ms from the answer until it was read, good: what read well enough, best first, back: what a second look took back, or the block only listed}.
only.json: {set: [messages]}; a set that is not in it is recorded whole. A source tree without the deeper look is recorded too, for the noise of a recording. Run it again to go on."""
import json, os, sys, tempfile, threading, time
from contextlib import closing
from datetime import date
from pathlib import Path

src, bge, base, adapter, out, only, *wanted = sys.argv[1:]; work = Path(tempfile.mkdtemp()); out = Path(out); out.mkdir(parents=True, exist_ok=True)
os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                  SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
import managed_server as server
server.load_model(); server.load_judge(); assert server.STATE["judge"] and server.STATE["one_pass"]
seen, real, B = {}, server.deeper.answer, server.deeper.BEHIND
def answer(sv, asked):  # the pool with the five and without them, and the best reading of each fact
    out = real(sv, asked)
    if "pool" in out:
        plain = {i for i, _ in real(sv, {**asked, "behind": ""})["pool"]}; seen.update(behind=bool(asked.get("behind")), pool=[i for i, _ in out["pool"]], more=[i for i, _ in out["pool"] if i not in plain], best={})
    else:
        for f in out["facts"]: seen["best"][f["fact_id"]] = max(seen["best"].get(f["fact_id"], -99.0), f["strict"])
    return out
server.deeper.answer = answer
from agents_memory_ledger import config, core, sidecar, when
from agents_memory_ledger.core import Memory
assert Path(core.__file__).is_relative_to(Path(src).resolve()), core.__file__
day, dated = [None], when.dated; core.when.dated = lambda text: dated(text, day[0]); only = {k: set(v) for k, v in json.loads(Path(only).read_text(encoding="utf-8")).items()}; start, asked = time.time(), 0

with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
    threading.Thread(target=http.serve_forever, daemon=True).start()
    for spec in wanted:
        path, which, part = (spec.split(":") + ["0/1"])[:3]; k, n = map(int, part.split("/")); file = out / f"{which}.jsonl"
        done = {json.loads(l)["id"] for l in file.read_text(encoding="utf-8").splitlines()} if file.exists() else set()
        for store in json.loads(Path(path).read_text(encoding="utf-8"))[which][k::n]:
            some = [m for m in store["messages"] if m["id"] not in done and (which not in only or m["id"] in only[which])]
            if not some: continue
            with tempfile.TemporaryDirectory(prefix="deep-") as tmp, open(file, "a", encoding="utf-8", newline="\n") as log:
                root = Path(tmp); s = config.engine_settings(config.load(root, {})); s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=60000); assert not s.get("semantic_wide")
                with closing(Memory(root, s, mapped_facts=False)) as mem:
                    p = mem.provider; [setattr(sys.modules[c.__module__], "_JUDGE_TIMEOUT", 60.0) for c in type(p).__mro__ if hasattr(sys.modules[c.__module__], "_JUDGE_TIMEOUT")]
                    server.DB = Path(p.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}
                    for name, (title, text, *kw) in store["facts"].items():
                        a = mem.call("fact_store", dict(action="add", title=title, content=text, keywords=(kw or [[]])[0], origin="said"))
                        if a.get("status") == "added": names[a["fact_id"]] = name
                    server.sync(); server.named.health(server.STATE, server.PROFILE)["named"] and server.named_index().hits(server.read_facts(), ())  # as the service's background thread does
                    for m in some:
                        day[0] = date.fromisoformat(m["today"]) if m.get("today") else None; session = f"m-{asked}"; seen.clear(); t = time.perf_counter()
                        got = mem.recall(m["text"], agent="bench", session_id=session, source="person", before=m.get("before") or ""); ms = 1000 * (time.perf_counter() - t); row = dict(id=m["id"], store=store["store"], given=[names[i] for i in got["fact_ids"]], ms=round(ms, 1), degraded=(got.get("degraded_reason") or "yes") if got["degraded"] else "")
                        if hasattr(mem, "deeper"):
                            t = time.perf_counter()
                            while mem.deeper._thread: time.sleep(.002)
                            held = mem.deeper._held.get(f"bench:{session}"); held = held if held and held[0] else None; row.update(ready=round(1000 * (time.perf_counter() - t), 1), good=[names[i] for i, _ in held[1]] if held else [], back=[names[i] for i in held[0]["not"]] if held else [])
                            mem.updates(agent="bench", session_id=session); more = mem.looked_deeper(agent="bench", session_id=session); row["deeper"] = [names[i] for i in more["fact_ids"]]; row["probe"] = dict(behind=seen.get("behind"), pool=[names[i] for i in seen.get("pool", [])], more=[names[i] for i in seen.get("more", [])], best={names[i]: round(v, 3) for i, v in seen.get("best", {}).items()}); assert not mem.looked_deeper(agent="bench", session_id=session)["count"]
                        asked += 1; log.write(json.dumps(row, ensure_ascii=False) + "\n")
                    log.flush(); os.fsync(log.fileno())
            print(which, store["store"], len(names), "facts |", asked, "messages |", round(time.time() - start), "s", flush=True)
    http.shutdown()
os._exit(0)
