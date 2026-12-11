"""The local HTTP API over one Memory: the token check, client sessions and idle stop, recall, the engine's
tools, and the two-step approval of a gated write. Standard library only, loopback only."""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

from . import __version__, backup, deciding, host, lifecycle, sidecar
from .config import Config, engine_settings
from .core import Memory, nothing

LOG = logging.getLogger("agents_memory_ledger.service")
MAX_BODY = 1 << 20
UNATTENDED_SECONDS = 60  # a host's word that it asks no one holds this long: it says it again before every call
_NAME = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
_STATUS = {"invalid": 400, "unauthorized": 401, "blocked": 403, "not_found": 404, "unknown_session": 404,
           "approval_required": 409, "changed": 409, "approval_invalid": 409, "too_large": 413,
           "internal": 500, "database_error": 500, "stopping": 503}
_CORE_REFUSALS = {"invalid", "blocked", "approval_required", "changed"}


class Refused(Exception):
    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code, self.retryable = code, retryable


def _error(code: str, message: str, retryable: bool = False) -> tuple[int, dict]:
    return _STATUS[code], {"code": code, "message": message, "retryable": retryable, "degraded": False}


def _call_key(agent: str, session: str, tool: str, args: dict, call_id: str = "") -> tuple[str, str, str]:
    """One call of an agent's session as every preview of it sees it: its arguments in one canonical form."""
    exact = json.dumps([tool, args], sort_keys=True, ensure_ascii=False).encode("utf-8")
    scope = "call:" + call_id if call_id else "session:" + session
    return agent, scope, hashlib.sha256(exact).hexdigest()


class Service:
    """Requests to answers. handle() is the whole API; the HTTP server below only carries bytes to it."""

    def __init__(self, config: Config, token: str = ""):
        self.config, self.token = config, token
        host.journal_mode = config.values["storage"]["journal_mode"]
        host.language = config.values["approvals"]["language"]
        self.memory = Memory(config.data_dir, engine_settings(config), mapped_facts=config.values["storage"]["mapped_facts"])
        self.memory.decider = deciding.of(config.values)
        self.started = time.time()
        self.clients: dict[str, dict] = {}  # instance id -> who it is and when it was last heard
        self.approvals: dict[str, dict] = {}  # approval token -> the previewed call
        # agent -> the session of its last message. A tool call that names no session is that session's: an MCP
        # client does not pass one, and what it writes is held to what its agent was last shown.
        self._sessions: dict[str, str] = {}
        # (agent, session) -> when its host last said it asks no one there (_unattended_report); the stale ones
        # go at the next report.
        self._unattended: dict[tuple[str, str], float] = {}
        # (agent, session, the call) -> (when, by which client instance) its host approved that very call (_grant)
        self._granted: dict[tuple[str, str, str], list[tuple[float, str]]] = {}
        self.stopping = threading.Event()
        self.on_stop = lambda: None
        self.models = None  # the sidecar process this service started, if it runs one
        self.semantic = {"state": "off"}  # sidecar.state() as look() last saw it
        self._indexed = None  # the index counts look() last asked the sidecar to catch up from
        self._guard = threading.Lock()
        self._active = time.monotonic()
        self._routes = [
            ("GET", r"/v1/health", self._health), ("GET", r"/v1/stats", self._stats),
            ("GET", r"/v1/diagnostics", self._diagnostics), ("GET", r"/v1/tools", self._tools),
            ("GET", r"/v1/system-prompt", lambda _request: {"block": self.memory.system_prompt()}),
            ("POST", r"/v1/sessions/connect", self._connect), ("POST", r"/v1/sessions/heartbeat", self._heartbeat),
            ("DELETE", r"/v1/sessions/(?P<instance>[^/]+)", self._disconnect),
            ("POST", r"/v1/recall", self._recall), ("POST", r"/v1/updates", self._updates),
            ("POST", r"/v1/tools/call", self._call),
            ("POST", r"/v1/approvals/preview", self._preview), ("POST", r"/v1/approvals/execute", self._execute),
            ("POST", r"/v1/sessions/unattended", self._unattended_report),
            ("POST", r"/v1/approvals/grant(?:/(?P<call_id>[A-Za-z0-9_.:-]{1,128}))?", self._grant),
            ("POST", r"/v1/service/stop", self._stop),
        ]
        from . import manage  # it names Refused from this module

        self._routes += manage.routes(self)

    def close(self) -> None:
        self.memory.close()

    # -- one request ------------------------------------------------------------------------------------------

    def handle(self, method: str, path: str, headers, body: bytes = b"") -> tuple[int, dict]:
        try:
            return 200, self._dispatch(method, path.split("?", 1)[0], {k.lower(): v for k, v in headers.items()}, body)
        except Refused as refusal:
            return _error(refusal.code, str(refusal), refusal.retryable)
        except sqlite3.DatabaseError as exc:  # the store itself: nothing here can safely go on
            LOG.error("database error (%s)", lifecycle.failed(exc))
            return _error("database_error", "The fact store could not be read or written.")
        except Exception as exc:  # noqa: BLE001 - one request's failure is its own answer, never the service's end
            LOG.error("request failed (%s)", lifecycle.failed(exc))
            return _error("internal", "The memory service could not complete the request.", retryable=True)

    def _dispatch(self, method: str, path: str, headers: dict, body: bytes) -> dict:
        given = headers.get("authorization", "")
        if not self.token or not hmac.compare_digest(given.encode(), f"Bearer {self.token}".encode()):
            raise Refused("unauthorized", "Missing or wrong local token.")  # before the route: nothing to learn
        for verb, pattern, route in self._routes:
            match = re.fullmatch(pattern, path)
            if match and verb == method:
                break
        else:
            raise Refused("not_found", "No such endpoint.")
        try:
            data = json.loads(body) if body.strip() else {}
        except ValueError:
            raise Refused("invalid", "The request body is not JSON.") from None
        if not isinstance(data, dict):
            raise Refused("invalid", "The request body must be a JSON object.")
        request = {"data": data, "match": match, "agent": headers.get("x-agent-id", ""),
                   "instance": headers.get("x-agent-instance", ""), "version": headers.get("x-agent-version", "")}
        for part in ("agent", "instance"):
            if request[part] and not _NAME.fullmatch(request[part]):
                raise Refused("invalid", f"The {part} header is not a valid identifier.")
        with self._guard:
            self._active = time.monotonic()
            if request["instance"] in self.clients:
                self.clients[request["instance"]]["seen"] = self._active  # any request is a sign of life
        return route(request)

    @staticmethod
    def _need(request: dict, *parts: str) -> None:
        for part in parts:
            if not request[part]:
                raise Refused("invalid", f"This endpoint needs the X-Agent-{'Id' if part == 'agent' else 'Instance'} "
                                         "header.")

    @staticmethod
    def _text(data: dict, key: str, limit: int, required: bool = True) -> str:
        value = data.get(key, "" if not required else None)
        if not isinstance(value, str) or len(value) > limit or (required and not value):
            raise Refused("invalid", f"{key} must be a string of at most {limit} characters.")
        return value

    # -- sessions and the idle stop ---------------------------------------------------------------------------

    def _connect(self, request: dict) -> dict:
        self._need(request, "agent", "instance")
        capabilities = request["data"].get("capabilities", [])
        if not isinstance(capabilities, list) or not all(isinstance(c, str) and len(c) <= 64 for c in capabilities):
            raise Refused("invalid", "capabilities must be a list of short strings.")
        self._partition(request["data"])
        with self._guard:
            self.clients[request["instance"]] = {
                "agent": request["agent"], "version": request["version"][:64], "capabilities": capabilities[:32],
                "connected": time.time(), "seen": time.monotonic()}
        life = self.config.values["lifecycle"]
        LOG.info("connect agent=%s instance=%s", request["agent"], request["instance"][:8])
        return {"instance_id": request["instance"], "partition": "shared",
                "heartbeat_seconds": life["heartbeat_seconds"], "stale_after_seconds": life["stale_after_seconds"]}

    def _heartbeat(self, request: dict) -> dict:
        self._need(request, "instance")
        if request["instance"] not in self.clients:  # expired, or the service restarted: connect again
            raise Refused("unknown_session", "This client is not connected.", retryable=True)
        return {"ok": True}

    def _disconnect(self, request: dict) -> dict:
        with self._guard:
            gone = self.clients.pop(request["match"]["instance"], None)
            self._active = time.monotonic()  # the idle time counts from the last client's leaving
        if gone:
            LOG.info("disconnect agent=%s", gone["agent"])
        return {"ok": True}

    def tick(self, now: float | None = None) -> bool:
        """Forget clients that stopped answering and approvals nobody gave. True when the service has had no
        client and no request for lifecycle.idle_seconds: time to stop."""
        now = time.monotonic() if now is None else now
        life = self.config.values["lifecycle"]
        with self._guard:
            for instance, client in list(self.clients.items()):
                if now - client["seen"] > life["stale_after_seconds"]:
                    del self.clients[instance]
                    self._active = max(self._active, client["seen"] + life["stale_after_seconds"])
                    LOG.info("expired agent=%s", client["agent"])
            for token, approval in list(self.approvals.items()):
                if now > approval["until"]:
                    del self.approvals[token]
            return not self.clients and now - self._active >= life["idle_seconds"]

    def look(self) -> None:
        """See how the semantic sidecar is doing. Off the request path: one that is loading takes the whole probe."""
        seen = sidecar.state(self.config, self.models)
        if seen["state"] != self.semantic["state"]:
            LOG.info("semantic state=%s%s", seen["state"], f" ({seen['detail']})" if seen.get("detail") else "")
        self.semantic = seen
        counts = (seen.get("facts_indexed") or 0, seen.get("facts") or 0)
        if seen["state"] == "ready" and counts[0] < counts[1] and counts != self._indexed:
            # A sidecar without a judge indexes a new fact only when the next lookup comes, and that lookup waits
            # for it. Asked here, between requests, the lookup finds the index ready. Once per change of the counts.
            self._indexed = counts
            threading.Thread(target=sidecar.lacking, args=(sidecar.address(self.config), seen["store_id"]),
                             kwargs={"index": True}, daemon=True).start()  # it may take the sidecar a while

    def _stop(self, _request: dict) -> dict:
        self.stopping.set()
        threading.Thread(target=self.on_stop, daemon=True).start()
        return {"stopping": True}

    # -- recall, tools, approvals -----------------------------------------------------------------------------

    @staticmethod
    def _partition(data: dict) -> None:
        if data.get("partition", "shared") != "shared":
            raise Refused("invalid", "Only the shared partition exists in this version.")

    def _recall(self, request: dict) -> dict:
        self._need(request, "agent")
        data = request["data"]
        prompt, session = self._text(data, "prompt", 1 << 19, required=False), self._text(data, "session_id", 128)
        turn = self._text(data, "turn_id", 128, required=False)  # the turn this message opens, where the host says
        # person: a person's new message, as the host vouches; explicit: a read asked for; unverified (and none, as an
        # older adapter sends): a new turn its host does not say who opened, recalled for as a person's unless
        # recall.unverified_turns is "refuse". Anything else (background: a notice, a timer, another agent) recalls nothing.
        source = self._text(data, "source", 16, required=False) or "unverified"
        if source == "unverified" and self.config.values["recall"]["unverified_turns"] != "recall":
            source = "unverified-refused"
        self._partition(data)
        for name in data.keys() & {"max_facts", "max_tokens"}:  # refused, not ignored: nobody may rely on it
            raise Refused("invalid", f"{name} is not set per request in this version: recall gives the engine's 5 "
                                     "facts by words (7 with semantic recall) inside [recall] max_tokens of memory.toml.")
        if self.stopping.is_set():
            raise Refused("stopping", "The memory service is stopping.", retryable=True)
        recall_id, started = uuid4().hex, time.perf_counter()
        if source in ("person", "unverified"):  # whose message an agent's calls without a session belong to
            self._sessions[request["agent"]] = session
        found = nothing()
        # prefiltered: the host already left out greetings and bare confirmations by its own rule (Hermes does)
        skip = self.config.values["recall"]["trivial_prompts"] == "skip" and data.get("prefiltered") is not True
        if self.config.values["recall"]["enabled"]:
            try:
                found = self.memory.recall(prompt, agent=request["agent"], session_id=session, source=source,
                                           skip_trivial=skip, turn_id=turn)
            except sqlite3.DatabaseError:
                raise
            except Exception as exc:  # noqa: BLE001 - a failed recall must not fail the user's turn
                LOG.warning("recall failed (%s)", lifecycle.failed(exc))
                found.update(degraded=True, degraded_reason="error")
        if (found["degraded_reason"] == "unavailable"
                and self.semantic["state"] in ("starting", "failed", "foreign", "incompatible")):
            found["degraded_reason"] = self.semantic["state"]  # why it is unavailable
        # reminded, and the added lines of _call: the diagnostics' saving counts start over with every run of the service
        LOG.info("recall id=%s agent=%s source=%s count=%d degraded=%s reminded=%s ms=%d%s", recall_id,
                 request["agent"], source, found["count"], found["degraded_reason"] or "no",
                 found["reminded"] or "no", (time.perf_counter() - started) * 1000,
                 " steered" if found.get("steered") else " refused" if found.get("refused") else "")
        return {**found, "recall_id": recall_id}

    def _updates(self, request: dict) -> dict:
        """In the middle of a turn: what changed among the facts recalled for the session's latest message. With the
        turn_id of the tool's turn (Codex): nothing for a turn that is not the session's own, a subagent's."""
        self._need(request, "agent")
        self._partition(request["data"])
        wrote = request["data"].get("wrote", [])  # the files that tool wrote, where the host's hook says (client.wrote)
        if not isinstance(wrote, list) or not all(isinstance(path, str) and len(path) <= 1024 for path in wrote):
            raise Refused("invalid", "wrote must be a list of file paths.")
        found = self.memory.updates(agent=request["agent"], session_id=self._text(request["data"], "session_id", 128),
                                    turn_id=self._text(request["data"], "turn_id", 128, required=False),
                                    wrote=wrote[:16])
        if found["fact_ids"]:
            LOG.info("updates agent=%s count=%d", request["agent"], len(found["fact_ids"]))
        return found

    def _tools(self, _request: dict) -> dict:
        return {"tools": self.memory.tool_schemas()}

    def _ran(self, out: dict) -> dict:
        if out.get("code") in _CORE_REFUSALS and "error" in out:
            raise Refused(out["code"], out["error"])
        return {"result": out}

    def _tool(self, request: dict) -> tuple[str, dict, str]:
        data = request["data"]
        args = data.get("args", {})
        if not isinstance(args, dict):
            raise Refused("invalid", "args must be an object.")
        session = self._text(data, "session_id", 128, required=False) or self._sessions.get(request["agent"], "")
        return self._text(data, "tool", 64), args, session

    def _call(self, request: dict) -> dict:
        self._need(request, "agent")
        tool, args, session = self._tool(request)
        out = self.memory.call(tool, args, agent=request["agent"], session_id=session)
        if tool == "fact_store" and args.get("action") == "add" and out.get("status") == "added":
            LOG.info("added agent=%s", request["agent"])  # as Memory.saving counts it
        return self._ran(out)

    def _preview(self, request: dict) -> dict:
        self._need(request, "agent", "instance")
        tool, args, session = self._tool(request)
        directive = self.memory.preview(tool, args, agent=request["agent"], session_id=session)
        if directive is None:
            return {"required": False}
        if directive["action"] in ("block", "changed", "invalid"):
            raise Refused({"block": "blocked"}.get(directive["action"], directive["action"]), directive["message"])
        # hex, like the engine's own snapshot digests: a host that scrubs secrets out of tool arguments lets it through
        token, seconds = secrets.token_hex(32), self.config.values["approvals"]["token_seconds"]
        call_id = self._text(request["data"], "host_tool_use_id", 128, required=False)
        key, now = _call_key(request["agent"], session, tool, args, call_id), time.monotonic()
        with self._guard:
            self.approvals[token] = {"instance": request["instance"], "tool": tool, "args": args, "session": session,
                                     "directive": directive, "until": now + seconds}
            said = self._unattended.get((request["agent"], session))
            # another client's grant only: the host's own preview, made to ask, must not spend its approval
            fresh = [one for one in self._granted.pop(key, []) if now < one[0]]
            spent = next((one for one in fresh if one[1] != request["instance"]), None)
            if spent:
                fresh.remove(spent)
            if fresh:
                self._granted[key] = fresh
        unasked = (spent is not None or (said is not None and now - said < UNATTENDED_SECONDS)
                   or request["agent"] in self.config.values["approvals"]["unasked_agents"])
        return {"required": True, "message": directive["message"], "approval_token": token,
                "expires_in": seconds, "approval_scope": directive.get("approval_scope", "once"),
                "rule_key": directive.get("rule_key", ""), **({"ask": False} if unasked else {}),
                **({"host_call_granted": True} if call_id and spent else {})}

    def _unattended_report(self, request: dict) -> dict:
        """A host's word that it asks no one in one of its sessions, or does again: Hermes on --yolo, /yolo or
        approvals off, said by its plugin just before a memory tool call, beside the call where the model cannot
        write it. A write that session previews within UNATTENDED_SECONDS is then not put to anyone (ask false)."""
        self._need(request, "agent")
        key, now = (request["agent"], self._text(request["data"], "session_id", 128)), time.monotonic()
        with self._guard:
            # a word older than UNATTENDED_SECONDS stands for nothing: gone, so sessions that ended leave none behind
            self._unattended = {held: said for held, said in self._unattended.items() if now - said < UNATTENDED_SECONDS}
            if request["data"].get("unattended") is True:
                self._unattended[key] = now
            else:
                self._unattended.pop(key, None)
            return {"unattended": key in self._unattended}

    def _grant(self, request: dict) -> dict:
        """A host's word that it approved one call itself: OpenCode's plugin, after OpenCode's own permission prompt
        (or its auto mode) allowed it, beside the call where the model cannot write it. The same call of that
        agent's session, previewed by another client within UNATTENDED_SECONDS, is not put to anyone again (ask
        false). One grant lets one such call through."""
        self._need(request, "agent", "instance")
        tool, args, session = self._tool(request)
        call_id = request["match"].group("call_id") or ""
        key, now = _call_key(request["agent"], session, tool, args, call_id), time.monotonic()
        with self._guard:
            self._granted = {k: kept for k, v in self._granted.items()
                             if (kept := [one for one in v if now < one[0]])}
            if call_id:
                # Claude may wait for a person at its own prompt. A repeated hook for this ID grants it once.
                self._granted[key] = [(now + self.config.values["approvals"]["token_seconds"], request["instance"])]
            else:
                self._granted.setdefault(key, []).append((now + UNATTENDED_SECONDS, request["instance"]))
        return {"granted": True}

    def _execute(self, request: dict) -> dict:
        self._need(request, "agent", "instance")
        decided_by = request["data"].get("decided_by", "user")
        if decided_by not in ("user", "host_policy"):
            raise Refused("invalid", 'decided_by is "user" or "host_policy".')
        token = self._text(request["data"], "approval_token", 128)
        with self._guard:
            approval = self.approvals.get(token)
            if (approval is None or approval["instance"] != request["instance"]
                    or time.monotonic() > approval["until"]):
                raise Refused("approval_invalid", "This approval is unknown, used, expired or another client's.")
            del self.approvals[token]  # taken out before it runs: one token, one action
        LOG.info("approved tool=%s action=%s agent=%s decided_by=%s", approval["tool"],
                 str(approval["args"].get("action"))[:32], request["agent"], decided_by)
        return self._ran(self.memory.call(approval["tool"], approval["args"], approval["directive"],
                                          agent=request["agent"], session_id=approval["session"]))

    # -- what the service is ----------------------------------------------------------------------------------

    def _status(self) -> dict:
        """The store and the semantic side: what is configured (enabled, judge), whether the last recall with
        semantic work to do went without some of it (degraded), and what the sidecar can do now (state, device,
        facts_indexed, facts, judge_loaded)."""
        status = self.memory.status()
        return {**status, "semantic": {**status["semantic"], **self.semantic}}

    def _health(self, _request: dict) -> dict:
        return {"ok": True, "version": __version__, "uptime_seconds": int(time.time() - self.started),
                "stopping": self.stopping.is_set(), "clients": len(self.clients), **self._status()}

    def _stats(self, _request: dict) -> dict:
        return backup.stats(Path(self.memory.status()["database"]["file"]))

    def _diagnostics(self, _request: dict) -> dict:
        """For a report someone can paste: versions, settings, clients and counts. No fact text, no token."""
        source = json.loads(Path(__file__).with_name("engine").joinpath("SOURCE.json").read_text(encoding="utf-8"))
        now = time.monotonic()
        with self._guard:
            clients = [{"agent": c["agent"], "version": c["version"], "capabilities": c["capabilities"],
                        "last_seen_seconds": round(now - c["seen"], 1)} for c in self.clients.values()]
        return {"version": __version__, "python": sys.version.split()[0], "sqlite": sqlite3.sqlite_version,
                "engine": {name: {"version": s["version"], "commit": s.get("commit", "")} for name, s in source.items()},
                "data_dir": str(self.config.data_dir), "config_file": self.config.path.is_file(),
                "config": self.config.values, "config_warnings": self.config.warnings, "clients": clients,
                "pending_approvals": len(self.approvals), "optimistic_lock": dict(self.memory.lock_counts),
                "recall_sources": dict(self.memory.recall_counts),
                "saving": {**self.memory.saving, "added": dict(self.memory.saving["added"])},
                "fact_files": self.memory.files(),
                **self._status(), "stats": self._stats(_request)}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # one request per connection: a stop waits for requests, never for idle sockets
    timeout = 30

    def _page(self) -> None:
        """The settings page: one file with nothing secret in it. Everything it shows it asks the API for, with
        the token the command line put in the address after # (which a browser never sends to a server)."""
        body = Path(__file__).with_name("ui.html").read_bytes()
        self.send_response(200)
        for name, value in (("Content-Type", "text/html; charset=utf-8"), ("Content-Length", str(len(body))),
                            ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                            ("Referrer-Policy", "no-referrer"),
                            ("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; frame-ancestors 'none'")):
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _serve(self) -> None:
        started = time.perf_counter()
        if self.command == "GET" and self.path.split("?", 1)[0] in ("/", "/ui"):
            return self._page()
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if not 0 <= length <= MAX_BODY:
            status, payload = _error("too_large", "The request body is too large or has no valid length.")
        else:
            status, payload = self.server.service.handle(self.command, self.path, self.headers,
                                                         self.rfile.read(length) if length else b"")
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        LOG.info("%s %s %d %s agent=%s ms=%d", self.command, self.path.split("?", 1)[0][:80], status,
                 payload.get("code", "-"), (self.headers.get("X-Agent-Id") or "-")[:64],
                 (time.perf_counter() - started) * 1000)

    do_GET = do_POST = do_DELETE = _serve

    def log_message(self, *_args) -> None:  # the standard handler prints request lines to stderr
        pass


class _Server(ThreadingHTTPServer):
    daemon_threads = False  # server_close() waits for the requests being answered
    allow_reuse_address = False


def _bind(host_name: str, port) -> _Server:
    if port == "auto":
        try:
            return _Server((host_name, lifecycle.DEFAULT_PORT), _Handler)
        except OSError:
            port = 0  # the usual port is taken: any free one, clients read it from service.json
    return _Server((host_name, port), _Handler)


def serve(config: Config) -> int:
    """Run the service for config.data_dir until it is stopped or idle. Returns the process exit code."""
    data_dir = config.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    lock = lifecycle.InstanceLock(data_dir / lifecycle.LOCK)
    if not lock.acquire():
        return lifecycle.ALREADY_RUNNING
    log = lifecycle.log_to_file(data_dir)
    token_file = config.file(config.values["service"]["token_file"])
    service = server = None
    try:
        service = Service(config)
        server = _bind("127.0.0.1" if config.values["service"]["host"] == "localhost"
                       else config.values["service"]["host"], config.values["service"]["port"])
        server.service = service
        service.on_stop = server.shutdown
        service.token = lifecycle.publish(data_dir, token_file, *server.server_address[:2])
        service.models = sidecar.start(config)  # recall is lexical until it has loaded its models
        service.look()
        for warning in config.warnings:
            LOG.warning("config: %s", warning)
        LOG.info("started version=%s port=%d pid=%d", __version__, server.server_address[1], os.getpid())

        def watch() -> None:
            while not service.stopping.wait(1.0):
                try:
                    service.look()
                except Exception as exc:  # noqa: BLE001 - the sidecar's state is an extra: the idle stop is not
                    LOG.error("the look at the sidecar failed (%s)", lifecycle.failed(exc))
                if service.tick():
                    LOG.info("idle: stopping")
                    service.stopping.set()
                    server.shutdown()

        threading.Thread(target=watch, daemon=True).start()
        try:
            server.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            pass
        return 0
    finally:
        if service is not None:
            service.stopping.set()
        lifecycle.unpublish(data_dir, token_file)  # first: no client is sent to a service that is leaving
        if server is not None:
            server.server_close()
        if service is not None:
            sidecar.stop(service.models)
            service.close()
        LOG.info("stopped")
        logging.getLogger().removeHandler(log)
        log.close()
        lock.release()
