"""What the second hop of an automatic recall brings: the product's own decisions, and every reading of the hop, message by message.
    python hop.py run <sets.json> <src dir> <bge-m3 dir> <instinct-2b dir> <adapter.safetensors> <out.jsonl> <set> [every]
    python hop.py report <out.jsonl> ...        counts only
A set is a list of stores {store, facts: {name: [title, text, [keywords]]}, messages: [[id, kind, text, right names]]}."""
import json, os, sys, tempfile, threading, time
from contextlib import closing
from pathlib import Path


def run(sets, src, bge, base, adapter, out, which, every="1"):
    work = Path(tempfile.mkdtemp())
    os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                      SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
    sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
    import managed_server as server
    server.load_model(); server.load_judge(); assert server.STATE["judge"] and server.STATE["one_pass"]
    from agents_memory_ledger import config, sidecar
    from agents_memory_ledger.core import Memory
    from agents_memory_ledger.engine.semantic import judged_recall
    import numpy as np

    def links(mem, text, bridges, i):
        """how a candidate hangs on: its cosine to the message, to the nearest of the facts it was reached from; the words it shares with them that few
        facts hold, as [facts holding it, whether it looks like a name or a number]"""
        v = server.STATE["vecs"]; asked = np.asarray(server.STATE["model"].encode([text[:500]], normalize_embeddings=True, show_progress_bar=False)[0]); inverted, tokens, df, total = mem.provider._two_hop_index()
        most = max(judged_recall.TWO_HOP_MAX_DF_FLOOR, int(total * judged_recall.TWO_HOP_MAX_DF_RATIO)); shared = {t for b in bridges for t in tokens[b] & tokens[i] if 2 <= df[t] <= most}
        return round(float(asked @ v[i]), 4), round(max(float(v[b] @ v[i]) for b in bridges), 4), sorted([df[t], int(any(c.isdigit() for c in t) or any(c in "-_." for c in t))] for t in shared)[:6]
    start, asked = time.time(), 0; pick = judged_recall.two_hop_pick; judged_recall.two_hop_pick = lambda rows, **k: (hop.extend((r["fact_id"], r["strict"]) for r in rows), pick(rows, **k))[1]
    choose = judged_recall.two_hop_candidates; judged_recall.two_hop_candidates = lambda shown, index, **k: (first.extend(shown), choose(shown, index, **k))[1]; first = []
    settle = judged_recall.decide; judged_recall.decide = lambda rows, *a, **k: (alone.update({r["fact_id"]: round(r["strict"], 4) for r in rows if "strict" in r}), settle(rows, *a, **k))[1]; alone = {}
    done = {json.loads(l)["id"] for l in Path(out).read_text(encoding="utf-8").splitlines()} if Path(out).exists() else set(); hop = []
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http, open(out, "a", encoding="utf-8", newline="\n") as log:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        for store in json.loads(Path(sets).read_text(encoding="utf-8"))[which]:
            todo = [m for m in store["messages"][::int(every)] if m[0] not in done]
            if not todo: continue
            with tempfile.TemporaryDirectory(prefix="hop-") as tmp:
                root = Path(tmp); s = config.engine_settings(config.load(root, {})); s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=60000)
                with closing(Memory(root, s, mapped_facts=False)) as mem:
                    judge = sys.modules[type(mem.provider).__mro__[1].__module__]; judge._JUDGE_TIMEOUT = 60.0
                    server.DB = Path(mem.provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}
                    for name, (title, text, *keywords) in store["facts"].items():
                        a = mem.call("fact_store", dict(action="add", title=title, content=text, keywords=(keywords or [[]])[0], origin="said"))
                        if a.get("status") == "added": names[a["fact_id"]] = name
                    server.sync()
                    for ident, kind, text, right in todo:
                        hop.clear(); first.clear(); alone.clear(); got = mem.recall(text, agent="bench", session_id=ident, source="person"); asked += 1
                        log.write(json.dumps(dict(id=ident, store=store["store"], kind=kind, yes=right, degraded=got.get("degraded_reason") if got["degraded"] else "", shown=[names[i] for i in got["fact_ids"]], alone={names[i]: v for i, v in alone.items()}, hop=[[names[i], round(v, 4), *links(mem, text, first[:2], i)] for i, v in hop])) + "\n")
                    log.flush()
            print(which, store["store"], len(names), "facts |", asked, "messages", round(time.time() - start), "s", flush=True)
        http.shutdown()
    os._exit(0)


def report(*paths):
    for p in paths:
        rows = [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines()]; late = sum(bool(r["degraded"]) for r in rows); rows = [r for r in rows if not r["degraded"]]
        kinds = {"alone": [r for r in rows if r["kind"] == "clean"], "long": [r for r in rows if r["kind"] != "clean"]} if any(r["kind"] == "clean" for r in rows) else {"all": rows}
        for k, some in kinds.items():
            ran = [r for r in some if r["hop"]]; read = [(f in r["yes"], v) for r in ran for f, v, *_ in r["hop"]]; up = [(y, v) for y, v in read if v >= 3.0]
            print(f"{Path(p).stem} {k}: {len(some)} messages ({late} degraded), the hop ran for {len(ran)} and read {len(read)} facts, {sum(y for y, _ in read)} of them needed | from 3.0 given: {sum(y for y, _ in up)} right, {sum(not y for y, _ in up)} wrong",
                  "| lower:", "  ".join(f"{t}: {sum(y and v >= t for y, v in read)}/{sum(not y and v >= t for y, v in read)}" for t in (2, 1, 0, -1)), f"| all given {sum(f in r['yes'] for r in some for f in r['shown'])} right {sum(f not in r['yes'] for r in some for f in r['shown'])} wrong of {sum(len(r['yes']) for r in some)}")


if __name__ == "__main__": dict(run=run, report=report)[sys.argv[1]](*sys.argv[2:])
