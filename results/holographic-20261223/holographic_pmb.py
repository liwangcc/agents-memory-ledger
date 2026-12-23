"""PrecisionMemBench's /add, /search, /reset and /wait over Holographic, one store per user_id, as benchmarks/run_holographic.py sets it up: what its own
recall shows before a turn, in its order. No keywords, no threshold or ranking of the wrapper's own. The harness reads an error as "nothing returned", so each is printed.
    python holographic_pmb.py <port> [<bge-m3>]      PYTHONPATH=src;benchmarks; without a model it runs on words only, as it comes"""
import json, re, sys, tempfile, uuid
from http.server import BaseHTTPRequestHandler, HTTPServer  # one request at a time
from pathlib import Path
from agents_memory_ledger.engine.holographic import HolographicMemoryProvider
import run_holographic as rh
PORT, MODEL = int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None
EMBED = f"http://127.0.0.1:{rh._start_bge_server(Path(MODEL))[1]}/v1" if MODEL else None
STORES = {}


def store(user):
    if user not in STORES:
        root = tempfile.mkdtemp(prefix="holo-pmb-"); cfg = dict(db_path=str(Path(root) / "memory_store.db"), min_trust_threshold=0.3, prefetch_repeat_turns=6, recall_indicator=False)
        if EMBED: cfg.update(embeddings="on", embedding_url=EMBED, embedding_model="bge-m3", embedding_timeout=3.0)
        p = HolographicMemoryProvider(cfg); p.initialize("bench-seed", hermes_home=root, agent_context="primary"); STORES[user] = (p, {})
    return STORES[user]


def add(req):
    p, ids = store(req["user_id"]); got = json.loads(p.handle_tool_call("fact_store", dict(action="add", origin="said", content=req["text"])))
    if got.get("fact_id") is None: raise RuntimeError(f"add failed: {got}")
    ids[int(got["fact_id"])] = req["metadata"]["beliefId"]; return dict(ok=True)


def wait(_=None):
    for p, ids in STORES.values() if EMBED else ():
        for _ in range(10):
            p._catch_up_vectors()
            if not p._retriever.vector_index(p._embedding.tag).pending(100, allowed=lambda _t: True): break
        if p._store._conn.execute("SELECT COUNT(*) FROM fact_embeddings").fetchone()[0] != len(ids): raise RuntimeError("not every fact has a vector")
    return dict(ok=True)


def search(req):
    if req["user_id"] not in STORES: return dict(results=[])
    p, ids = STORES[req["user_id"]]; shown = [int(m) for m in re.findall(r"(?m)^-\s+#(\d+)\b", p.prefetch(req["query"], session_id=uuid.uuid4().hex) or "")]
    return dict(results=[dict(id=ids[i], memory="", metadata=dict(beliefId=ids[i])) for i in shown if i in ids][:int(req.get("limit", 20))])


def reset(_=None):
    for p, _ in STORES.values(): p.shutdown()
    STORES.clear(); return dict(ok=True)


class Handler(BaseHTTPRequestHandler):
    def work(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        try: code, out = 200, {"/add": add, "/search": search, "/wait": wait, "/reset": reset}[self.path](body); print(self.path, flush=True)
        except Exception as e: code, out = 500, dict(error=str(e)); print("ERROR", self.path, repr(e), flush=True)
        data = json.dumps(out).encode(); self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    do_POST = do_DELETE = work
    def log_message(self, *a): pass


if __name__ == "__main__":
    print("up", PORT, "BGE-M3" if EMBED else "words only", flush=True); HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
