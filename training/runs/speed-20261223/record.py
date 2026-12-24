"""The push path of the product on whole sets, recorded once so that every rule can be tried offline: retrieval, the base's checks, the cut
into sentences and the judge are the product's (INT8, shipped adapter); only the two decisions are written down instead of made.
    python record.py <push-sets.json> <src dir> <bge-m3 dir> <instinct-2b dir> <adapter.safetensors> <out.jsonl> <set> [nearest]
A set is a list of stores {store, facts: {name: [title, text]}, messages: [[id, kind, text, right names]]}. nearest: how many of the
closest facts the judge reads (the product: 5). Goes on where it stopped."""
import json, os, sys, tempfile, threading, time
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

sets, src, bge, base, adapter, out, which, *more = sys.argv[1:]; nearest = int(more[0]) if more else 5
work = Path(tempfile.mkdtemp())
os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                  SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
import managed_server as server
server.load_model(); server.load_judge(); server.JUDGE_NEAREST = {"cuda": nearest}
assert server.STATE["judge"] and (server.STATE.get("one_pass") or os.environ.get("BATCHES")), "the judge or the one-pass reader is missing"  # BATCHES: a source from before it
from agents_memory_ledger import config, sidecar
from agents_memory_ledger.core import Memory
from agents_memory_ledger.engine.semantic import judged_recall, pieces

judged_recall.TOP_K = max(judged_recall.TOP_K, nearest)
done = {json.loads(l)["id"] for l in Path(out).read_text(encoding="utf-8").splitlines()} if Path(out).exists() else set()
start, asked = time.time(), 0
with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http, open(out, "a", encoding="utf-8", newline="\n") as log:
    threading.Thread(target=http.serve_forever, daemon=True).start()
    for store in json.loads(Path(sets).read_text(encoding="utf-8"))[which]:
        todo = [m for m in store["messages"] if m[0] not in done and os.environ.get("KIND", "") in ("", "clean" if m[1] == "clean" else "long")][::int(os.environ.get("EVERY", "1"))]
        if not todo: continue
        with tempfile.TemporaryDirectory(prefix="push-") as tmp:
            root = Path(tmp); s = config.engine_settings(config.load(root, {}))
            s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=20000, semantic_two_hop=False)
            with closing(Memory(root, s, mapped_facts=False)) as mem:
                server.DB = Path(mem.provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}
                for name, (title, text) in store["facts"].items():
                    a = mem.call("fact_store", dict(action="add", title=title, content=text, keywords=[], origin="said"))
                    if a.get("status") == "added": names[a["fact_id"]] = name
                server.sync(); seen = {}

                def on_push(rows, base_, words, ask, tau, cap, addable, *a, **k):
                    seen["whole"] = dict(ask=ask, cap=cap, base=[names[i] for i in base_], facts=[dict(f=names[f["fact_id"]], s=round(f["strict"], 4), cos=round(f.get("cos") or 0, 4), rank=f.get("rank"), words=f["fact_id"] in words, ok=f["fact_id"] in base_ or bool(addable(f["fact_id"]))) for f in rows if "strict" in f])
                    return [], []

                def added(provider, message, shown, fact, fits, identity, seconds, read=None):
                    cut = pieces.split(message); ask = [p for p in cut if provider._asks(p)] if len(cut) > 1 else []; seen["pieces"] = []
                    for r in provider._sidecar("/pieces", {"queries": ask, "k": int(os.environ.get("PIECES", "10")), "min_trust": provider._sem_min_trust}, seconds)["facts"] if ask else []:
                        f = fact(r["fact_id"]); q = ask[r["query"]]
                        seen["pieces"].append(dict(q=r["query"], f=names[r["fact_id"]], s=round(r["strict"], 4), rank=r["rank"], words=bool(f and provider._retriever.relevant(q, [f], provider._min_coverage)), ok=bool(f and fits(q, f))))
                    return []
                with patch.object(judged_recall, "decide", on_push), patch.object(pieces, "added", added):
                    for ident, kind, text, right in todo:
                        seen.clear(); got = mem.recall(text, agent="bench", session_id=ident, source="person")
                        log.write(json.dumps(dict(id=ident, store=store["store"], kind=kind, yes=right, degraded=got.get("degraded_reason") if got["degraded"] else "", **seen), ensure_ascii=False) + "\n"); asked += 1
                log.flush()
        print(which, store["store"], len(names), "facts of", len(store["facts"]), "|", asked, "messages", round(time.time() - start), "s", flush=True)
    http.shutdown()
os._exit(0)
