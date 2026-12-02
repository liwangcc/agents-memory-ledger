"""The semantic sidecar as this package runs it: the engine's own server (engine/semantic/managed_server.py),
unchanged, answering over HTTP/1.1. A client can then ask it which store it indexes and send its request over the
same connection, so the request reaches the process that answered and no other. Run with the Python that has
torch; standard library only here."""
import runpy
from http.server import BaseHTTPRequestHandler
from pathlib import Path

# The engine's handler takes this from its base class, and sends a Content-Length with every answer.
BaseHTTPRequestHandler.protocol_version = "HTTP/1.1"
runpy.run_path(str(Path(__file__).with_name("engine") / "semantic" / "managed_server.py"), run_name="__main__")
