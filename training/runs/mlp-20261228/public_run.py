"""LoCoMo (ten conversations, 1,986 questions) and LongMemEval-S (the 102 questions of benchmarks/lme_cases.py) through the product as it pushes before a turn, one source tree with one adapter.
    python public.py <src> <benchmarks dir> <bge-m3> <instinct-2b> <adapter> <out.jsonl> <locomo10.json> <longmemeval_s_cleaned.json> [part/parts]
A line a question: {set, i, qid, shown (as given, at most the first five counted elsewhere), all, gold, category, ms, late}. Nothing else than the question is told; every question in a session of its own."""
import json, os, sys, tempfile, threading, time
from contextlib import closing
from pathlib import Path

src, bench, bge, base, adapter, out, locomo, lme = sys.argv[1:9]; k, n = map(int, (sys.argv[9] if len(sys.argv) > 9 else "0/1").split("/"))
work = Path(tempfile.mkdtemp())
os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                  SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic")), bench]
import managed_server as server
server.load_model(); server.load_judge(); assert server.STATE["judge"] and server.STATE["one_pass"]
from agents_memory_ledger import config, sidecar
from agents_memory_ledger.core import Memory
import ast, types
tree = ast.parse(Path(bench, "locomo_local.py").read_text(encoding="utf-8")); only = types.ModuleType("only"); exec(compile(ast.Module([x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "prepare"], []), "locomo_local", "exec"), dict(re=__import__("re"), datetime=__import__("datetime").datetime, timedelta=__import__("datetime").timedelta), only.__dict__)
from lme_cases import cases


def title_of(text):  # ledger_service.py's
    text = " ".join(text.split()); return text if len(text) <= 40 else text[:41].rsplit(" ", 1)[0] if " " in text[:41] else text[:40]


stores = []
for i, sample in enumerate(json.loads(Path(locomo).read_bytes())):
    f = only.prepare(sample); stores.append(("locomo", i, {x["id"]: x["content"] for x in f["facts"]}, [(q["id"], q["text"], q["gold"], q["category"]) for q in f["queries"]]))
for i, c in enumerate(cases(lme)): stores.append(("lme", i, c["facts"], [(c["qid"], c["q"], c["refs"], "abstain" if c["abstain"] else "update")]))
done = {(r["set"], r["i"], r["qid"]) for r in map(json.loads, Path(out).read_text(encoding="utf-8").splitlines())} if Path(out).exists() else set(); start = time.time()
with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http, open(out, "a", encoding="utf-8", newline="\n") as log:
    threading.Thread(target=http.serve_forever, daemon=True).start()
    for name, i, facts, asked in stores[k::n]:
        todo = [q for q in asked if (name, i, q[0]) not in done]
        if not todo: continue
        with tempfile.TemporaryDirectory(prefix="public-") as tmp:
            root = Path(tmp); s = config.engine_settings(config.load(root, {})); s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=60000)
            with closing(Memory(root, s, mapped_facts=False)) as mem:
                sys.modules[type(mem.provider).__mro__[1].__module__]._JUDGE_TIMEOUT = 60.0
                server.DB = Path(mem.provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}; bad = 0
                for key, text in facts.items():
                    a = mem.call("fact_store", dict(action="add", title=title_of(text) if name == "locomo" else key, content=text, keywords=[], origin="said"))
                    if a.get("status") in ("added", "exists"): names.setdefault(a["fact_id"], key)
                    else: bad += 1
                server.sync(); hasattr(server, "named_index") and server.named.health(server.STATE, server.PROFILE)["named"] and server.named_index().hits(server.read_facts(), ())
                for qid, text, gold, category in todo:
                    t = time.perf_counter(); got = mem.recall(text, agent="bench", session_id=f"{name}/{i}/{qid}", source="person"); ms = round((time.perf_counter() - t) * 1000, 1)
                    log.write(json.dumps(dict(set=name, i=i, qid=qid, shown=[names[x] for x in got["fact_ids"]][:5], all=len(got["fact_ids"]), gold=gold, category=category, ms=ms, late=(got.get("degraded_reason") or "yes") if got["degraded"] else "")) + "\n")
                log.flush()
        print(name, i, len(facts), "facts", bad, "not kept |", len(todo), "asked |", round(time.time() - start), "s", flush=True)
    http.shutdown()
os._exit(0)
