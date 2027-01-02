"""A stand-in for the semantic sidecar: answers /health and its lookups as the real one does, loads no model, and
writes down the environment the service gave it. Like the real one it takes its port first and answers only once
it has "loaded". Environment: FAKE_SIDECAR_LOAD (seconds that takes), FAKE_SIDECAR_DELAY,
FAKE_SIDECAR_JUDGE_DELAY and FAKE_SIDECAR_SYNC_DELAY (seconds a lookup, a judged lookup and an index request
take), FAKE_SIDECAR_FACTS (facts the store holds and the index still lacks), FAKE_SIDECAR_STORE (the store it says it indexes, when not the one it was given),
FAKE_SIDECAR_FOREIGN_AFTER (lookups after which it says it indexes another store), FAKE_SIDECAR_DROP and
FAKE_SIDECAR_FAIL (a route it hangs up on without an answer, and one it answers with 503), FAKE_SIDECAR_SEEN. Its
judge keeps every fact it is asked about, unless FAKE_SIDECAR_STRICT gives the logit it reads them all with;
FAKE_SIDECAR_CLOSEST: /judge also returns the store's other facts as the closest, unread.
FAKE_SIDECAR_AFTER: the logit it reads the store's facts with behind a message (what the agent said or does). As Instinct 4B
("choose") too.
FAKE_SIDECAR_DEVICE: the device it says it runs on
(cpu). FAKE_SIDECAR_ADAPTER: the SHA-256 it gives for its judge's adapter. /health also counts the requests it got. Like the sidecar the package runs, it keeps a connection open
between requests, unless FAKE_SIDECAR_HTTP10 is set. Given a reminder adapter it says on CUDA that it holds one, and
its /keep takes a sentence with "copper" in it for one that states something to keep."""
import json
import os
import sqlite3
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from socketserver import TCPServer

SEEN = {name: os.environ.get(name, "") for name in (
    "SEMANTIC_DB", "SEMANTIC_STORE_ID", "SEMANTIC_PORT", "SEMANTIC_MODEL", "SEMANTIC_CLIENT_PID", "SEMANTIC_JUDGE_MODEL",
    "SEMANTIC_JUDGE_ADAPTER", "SEMANTIC_JUDGE_PROFILE")}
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
                      "judge_profile": SEEN["SEMANTIC_JUDGE_PROFILE"] or ("instinct-2b-int8" if SEEN["SEMANTIC_JUDGE_MODEL"] else None),
                      "judge_adapter_sha256": os.environ.get("FAKE_SIDECAR_ADAPTER"), "device": DEVICE, "facts_indexed": 0, "facts": FACTS, "asked": ASKED})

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
        strict = float(os.environ.get("FAKE_SIDECAR_STRICT", "5.0"))
        facts = [{"fact_id": fact, "cos": 0.9, "rank": place, "strict": strict} for place, fact in enumerate(ids)]
        if os.environ.get("FAKE_SIDECAR_CLOSEST") and asked.get("k"):
            with sqlite3.connect(SEEN["SEMANTIC_DB"]) as store:
                others = [row[0] for row in store.execute("SELECT fact_id FROM facts ORDER BY fact_id")
                          if row[0] not in ids]
            facts += [{"fact_id": fact, "cos": 0.85 - 0.01 * n, "rank": len(ids) + n}
                      for n, fact in enumerate(others)]
        after = []
        if os.environ.get("FAKE_SIDECAR_AFTER") and asked.get("before"):
            with sqlite3.connect(SEEN["SEMANTIC_DB"]) as store:
                after = [{"fact_id": row[0], "cos": 0.5, "rank": n, "strict": float(os.environ["FAKE_SIDECAR_AFTER"])}
                         for n, row in enumerate(store.execute("SELECT fact_id FROM facts ORDER BY fact_id"))
                         if row[0] not in asked.get("had" if asked.get("choose") else "seen", ())]
        if asked.get("choose"):
            self._answer({"facts": facts, "chosen": after, "bars": [0.75, 2.25], "pool": ids, "waited": 0.0})
            return
        self._answer({"candidates": [], "embedded": 0, "remaining": FACTS, "facts": facts, "after": after[:asked.get("behind")],
                      "scores": [0.93 if "copper" in sentence else 0.04 for sentence in asked.get("sentences") or []]})

    def log_message(self, *_args) -> None:
        pass


class Server(ThreadingHTTPServer):
    def server_bind(self):
        """As the real one's: without the look-up of the host's name, which on macOS can take half a minute."""
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


if __name__ == "__main__":
    if os.environ.get("FAKE_SIDECAR_SEEN"):
        with open(os.environ["FAKE_SIDECAR_SEEN"], "w", encoding="utf-8") as file:
            json.dump(SEEN, file)
    with Server(("127.0.0.1", int(SEEN["SEMANTIC_PORT"])), Handler) as server:
        time.sleep(LOAD)
        server.serve_forever()
