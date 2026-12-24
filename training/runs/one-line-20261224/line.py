"""a recall's requests with stand-in models, sidecar and client in two processes: each on its own connection, and all on one
   python line.py <src> <push-sets.json> [rounds]"""
import json, os, statistics, subprocess, sys, tempfile, time
from pathlib import Path
src, sets, *more = sys.argv[1:]; rounds = int(more[0]) if more else 150; sys.path.insert(0, src)
SERVER = '''
import os, sys, threading, sqlite3
import numpy as np
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/agents_memory_ledger/engine/semantic"]
import managed_server as server
class Model:
    def encode(self, texts, **k): v = np.ones((len(texts), 1024), "float32"); return v / np.linalg.norm(v, axis=1, keepdims=True)
server.STATE.update(ready=True, model=Model(), dim=1024, device="cpu", vecs={}, hashes={}); server.CACHE.mkdir(exist_ok=True); server.sync()
with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http: print(http.server_port, flush=True); http.serve_forever()
'''
from agents_memory_ledger import config, sidecar
from agents_memory_ledger.core import Memory
store = json.loads(Path(sets).read_text(encoding="utf-8"))["dev"][0]
with tempfile.TemporaryDirectory(prefix="line-", ignore_cleanup_errors=True) as tmp:
    root = Path(tmp); mem = Memory(root, config.engine_settings(config.load(root, {})), mapped_facts=False)
    for name, (title, text) in store["facts"].items(): mem.call("fact_store", dict(action="add", title=title, content=text, keywords=[], origin="said"))
    db = Path(mem.provider.store.db_path).resolve(); mem.close(); ident = sidecar.store_id(db)
    env = {**os.environ, "SEMANTIC_DB": str(db), "SEMANTIC_STORE_ID": ident, "SEMANTIC_CACHE": str(root / "index"), "SEMANTIC_LOG": "", "SEMANTIC_PORT": "9"}
    server = subprocess.Popen([sys.executable, "-c", SERVER, src], env=env, stdout=subprocess.PIPE, text=True); url = f"http://127.0.0.1:{server.stdout.readline().strip()}"
    ask = [("/sync", {"limit": 8}), ("/embed", {"texts": ["one"]}), ("/embed", {"texts": ["two"]})]
    def apart(n):
        sidecar.health(url, .5)
        for route, body in ask[:n]: assert sidecar.send(url, ident, route, body, 5.0)[0] == 200
    def together(n):
        line = sidecar.Line(); assert line.health(url, ident, .5, {})
        for route, body in ask[:n]: assert line.send(url, ident, route, body, 5.0)[0] == 200
        line.close()
    try:
        for n, name in ((2, "nothing given: health, sync, one reading"), (3, "a fact given: health, sync, two readings")):
            took = {apart: [], together: []}
            for i in range(rounds):
                for f in ((apart, together) if i % 2 else (together, apart)): t = time.perf_counter(); f(n); took[f].append((time.perf_counter() - t) * 1000)
            print(name, "|", " | ".join(f"{f.__name__}: median {statistics.median(v):.1f} mean {statistics.mean(v):.1f} p90 {sorted(v)[int(.9 * len(v))]:.1f} ms" for f, v in took.items()), flush=True)
    finally: server.terminate(); server.wait()
