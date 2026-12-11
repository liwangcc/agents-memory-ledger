"""Which store a semantic sidecar indexes and which process asks it: the identity the engine holds a sidecar to
(_store_id, responds_for_store) and the header it sends with every request (client_header). The sidecar itself is
started by this package's sidecar.py."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

_HOST = "127.0.0.1"


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _store_id(db: Path) -> str:
    return hashlib.sha256(os.path.normcase(str(db.resolve())).encode("utf-8")).hexdigest()


def _port(url: str) -> int | None:
    try:
        parsed = urlsplit(url)
        if (parsed.scheme == "http" and parsed.hostname in (_HOST, "localhost")
                and parsed.path in ("", "/") and not (parsed.query or parsed.fragment or parsed.username is not None)):
            return parsed.port or None
    except ValueError:
        pass
    return None


def client_header() -> dict:
    """The header that tells a sidecar which process is using it: it stops once all of them have exited."""
    return {"X-Hermes-Pid": str(os.getpid())}


def _request(url: str, route: str, body: dict | None = None, timeout: float = 1.0) -> dict:
    client = build_opener(_NoRedirect(), ProxyHandler({}))
    request = Request(url.rstrip("/") + route, None if body is None else json.dumps(body).encode(),
                      {"Content-Type": "application/json", **client_header()})
    with client.open(request, timeout=timeout) as response:
        parsed = json.loads(response.read(262_145))
    return parsed if isinstance(parsed, dict) else {}


def responds_for_store(url: str, identity: str, *, timeout: float = 0.2) -> bool:
    if _port(url) is None:
        return False
    try:
        health = _request(url, "/health", timeout=timeout)
        return health.get("ok") is True and health.get("store_id") == identity
    except (OSError, ValueError):
        return False
