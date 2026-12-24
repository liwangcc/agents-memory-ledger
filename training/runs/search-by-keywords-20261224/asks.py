"""The same wants put to the explicit search in several wordings: python asks.py run <push-sets.json> <messages.jsonl> <gold.json> <src> <bge-m3> <2b> <adapter> <out.jsonl> <name=file> ...   |   report <out.jsonl> <base name>"""
import json, os, random, sys, tempfile, threading, time
from contextlib import closing
from pathlib import Path
lines = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8-sig").splitlines() if l.strip()]
def run(sets, messages, gold, src, bge, base, adapter, out, *wordings):
    work = Path(tempfile.mkdtemp())
    os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                      SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
    sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
    import managed_server as server
    server.load_model(); server.load_judge(); server.wide_judge.load(server.STATE, None, "instinct-2b-int8", True, lambda *a: print("wide judge:", *a)); assert server.STATE["wide_profile"] and server.STATE["one_pass"]
    from agents_memory_ledger import config, sidecar
    from agents_memory_ledger.core import Memory
    from agents_memory_ledger.engine.semantic import wide_recall
    wide_recall.TIMEOUT = 60.0; store = json.loads(Path(sets).read_text(encoding="utf-8"))["dev"][0]; right = json.loads(Path(gold).read_text(encoding="utf-8")); start = time.time()
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http, open(out, "a", encoding="utf-8", newline="\n") as log, tempfile.TemporaryDirectory(prefix="asks-") as tmp:
        threading.Thread(target=http.serve_forever, daemon=True).start(); root = Path(tmp); s = config.engine_settings(config.load(root, {}))
        s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_wide=True, semantic_expand=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=60000)
        with closing(Memory(root, s, mapped_facts=False)) as mem:
            server.DB = Path(mem.provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}
            for f, (title, text, *_) in store["facts"].items():
                a = mem.call("fact_store", dict(action="add", title=title, content=text, keywords=[], origin="said"))
                if a.get("status") == "added": names[a["fact_id"]] = f
            server.sync(); mem.recall("warm up the words of this store", agent="bench", session_id="warm", source="explicit")
            while mem.provider._widener and mem.provider._widener._learning.locked(): time.sleep(.2)
            for wording in wordings:
                name, path = wording.split("=", 1)
                for r in lines(path):
                    q = r.get("q") or r["user"]; got = mem.recall(q, agent="bench", session_id=f"{name}|{r['id']}", source="explicit")
                    log.write(json.dumps(dict(id=r["id"], way=name, words=bool(wide_recall.keywords(q)), yes=right[r["id"]][1], shown=[names[i] for i in got["fact_ids"]], degraded=(got.get("degraded_reason") or "yes") if got["degraded"] else "")) + "\n")
                log.flush(); print(name, round(time.time() - start), "s", flush=True)
        http.shutdown()
    os._exit(0)
def interval(d, n=4000): rng = random.Random(0); s = sorted(sum(rng.choices(d, k=len(d))) for _ in range(n)); return f"({s[n // 40]:+d} to {s[-n // 40 - 1]:+d})"
def report(path, base):
    rows = lines(path); by = {}
    for r in rows: by.setdefault(r["way"], {})[r["id"]] = r
    tell = lambda r: (int(bool(set(r["shown"]) & set(r["yes"]))), int(bool(r["shown"]) and r["shown"][0] in r["yes"]), len(set(r["shown"]) - set(r["yes"])))
    for way, some in by.items():
        t = {i: tell(r) for i, r in some.items()}; b = {i: tell(r) for i, r in by[base].items()}; d = [[t[i][k] - b[i][k] for i in t] for k in range(3)]
        print(f"{way:12s} {len(t)} searches ({sum(bool(r['degraded']) for r in some.values())} degraded, {sum(r['words'] for r in some.values())} of a few words): found {sum(x[0] for x in t.values())}, first {sum(x[1] for x in t.values())}, other facts {sum(x[2] for x in t.values())}" + ("" if way == base else f" | against {base}: found {sum(d[0]):+d} {interval(d[0])}, first {sum(d[1]):+d} {interval(d[1])}, others {sum(d[2]):+d} {interval(d[2])}"))
if __name__ == "__main__": dict(run=run, report=report)[sys.argv[1]](*sys.argv[2:])
