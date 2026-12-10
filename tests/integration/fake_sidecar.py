"""A stand-in for the semantic sidecar: answers /health and its lookups as the real one does, loads no model, and
writes down the environment the service gave it. Like the real one it takes its port first and answers only once
it has "loaded". Environment: FAKE_SIDECAR_LOAD (seconds that takes), FAKE_SIDECAR_DELAY,
FAKE_SIDECAR_JUDGE_DELAY and FAKE_SIDECAR_SYNC_DELAY (seconds a lookup, a judged lookup and an index request
take), FAKE_SIDECAR_FACTS (facts the store holds and the index still lacks), FAKE_SIDECAR_STORE (the store it says it indexes, when not the one it was given),
FAKE_SIDECAR_FOREIGN_AFTER (lookups after which it says it indexes another store), FAKE_SIDECAR_DROP and
FAKE_SIDECAR_FAIL (a route it hangs up on without an answer, and one it answers with 503), FAKE_SIDECAR_SEEN. Its
judge keeps every fact it is asked about, unless FAKE_SIDECAR_STRICT gives the logit it reads them all with;
FAKE_SIDECAR_CLOSEST: /judge also returns the store's other facts as the closest, unread. Asked for the generic
reading, it finds only the first fact it is given relevant. FAKE_SIDECAR_DEVICE: the device it says it runs on
(cpu). /health also counts the requests it got. Like the sidecar the package runs, it keeps a connection open
between requests, unless FAKE_SIDECAR_HTTP10 is set. Given a reminder adapter it says on CUDA that it holds one, and
its /keep takes a sentence with "copper" in it for one that states something to keep."""
import json
import os
import sqlite3
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SEEN = {name: os.environ.get(name, "") for name in (
    "SEMANTIC_DB", "SEMANTIC_STORE_ID", "SEMANTIC_PORT", "SEMANTIC_MODEL", "SEMANTIC_CLIENT_PID", "SEMANTIC_JUDGE_MODEL",
    "SEMANTIC_JUDGE_ADAPTER", "SEMANTIC_KEEP_ADAPTER")}
DEVICE = os.environ.get("FAKE_SIDECAR_DEVICE", "cpu")
STORE = os.environ.get("FAKE_SIDECAR_STORE") or SEEN["SEMANTIC_STORE_ID"]
LOAD, DELAY = float(os.environ.get("FAKE_SIDECAR_LOAD", "0")), float(os.environ.get("FAKE_SIDECAR_DELAY", "0"))
JUDGE_DELAY, FACTS = float(os.environ.get("FAKE_SIDECAR_JUDGE_DELAY", "0")), int(os.environ.get("FAKE_SIDECAR_FACTS", "0"))
DELAYS = {"/judge": JUDGE_DELAY, "/sync": float(os.environ.get("FAKE_SIDECAR_SYNC_DELAY", "0"))}
FOREIGN_AFTER = int(os.environ.get("FAKE_SIDECAR_FOREIGN_AFTER", "0"))


ASKED: dict = {}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0" if os.environ.get("FAKE_SIDECAR_HTTP10") else "HTTP/1.1"

    def _answer(self, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        store = "another store" if FOREIGN_AFTER and ASKED.get("/candidates", 0) >= FOREIGN_AFTER else STORE
        self._answer({"ok": True, "store_id": store, "judge": bool(SEEN["SEMANTIC_JUDGE_MODEL"]),
                      "device": DEVICE, "keep": bool(SEEN["SEMANTIC_KEEP_ADAPTER"]) and DEVICE == "cuda",
                      "facts_indexed": 0, "facts": FACTS, "asked": ASKED})

    def do_POST(self) -> None:
        asked = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path != "/embed":  # keeping.py's library: asked for in the background, at a time of its own
            ASKED[self.path] = ASKED.get(self.path, 0) + 1
        if self.path == os.environ.get("FAKE_SIDECAR_DROP"):
            self.close_connection = True  # the connection ends with no answer
            return
        if self.path == os.environ.get("FAKE_SIDECAR_FAIL"):
            self.send_response(503)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")
            return
        time.sleep(DELAYS.get(self.path, DELAY))
        ids = asked.get("ids") or []
        if asked.get("reading") == "generic":
            ASKED["/judge generic"] = ASKED.get("/judge generic", 0) + 1
            facts = [{"fact_id": fact, "cos": 0.9, "rank": place, "generic": -9.0 if place else 0.0}
                     for place, fact in enumerate(ids)]
        else:
            strict = float(os.environ.get("FAKE_SIDECAR_STRICT", "5.0"))
            facts = [{"fact_id": fact, "cos": 0.9, "rank": place, "strict": strict} for place, fact in enumerate(ids)]
            if os.environ.get("FAKE_SIDECAR_CLOSEST") and asked.get("k"):
                with sqlite3.connect(SEEN["SEMANTIC_DB"]) as store:
                    others = [row[0] for row in store.execute("SELECT fact_id FROM facts ORDER BY fact_id")
                              if row[0] not in ids]
                facts += [{"fact_id": fact, "cos": 0.85 - 0.01 * n, "rank": len(ids) + n}
                          for n, fact in enumerate(others)]
        self._answer({"candidates": [], "embedded": 0, "remaining": FACTS, "facts": facts,
                      "scores": [0.93 if "copper" in sentence else 0.04 for sentence in asked.get("sentences") or []]})

    def log_message(self, *_args) -> None:
        pass


if __name__ == "__main__":
    if os.environ.get("FAKE_SIDECAR_SEEN"):
        with open(os.environ["FAKE_SIDECAR_SEEN"], "w", encoding="utf-8") as file:
            json.dump(SEEN, file)
    with ThreadingHTTPServer(("127.0.0.1", int(SEEN["SEMANTIC_PORT"])), Handler) as server:
        time.sleep(LOAD)
        server.serve_forever()
