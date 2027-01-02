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
from collections import OrderedDict
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer
from uuid import uuid4

from . import __version__, backup, daily, handoff, host, lifecycle, listing, sidecar, tidy, turn_recall
from .adapters import edits_fact, whole
from .config import RERANKER_RETIRED, Config, engine_settings
from .core import Memory, is_trivial, nothing
from .engine.semantic.power import full_speed

LOG = logging.getLogger("agents_memory_ledger.service")
MAX_BODY = 1 << 20
ANSWER = .3  # seconds of what a client allows (within) that are kept for laying out what was found, and for the way back
LOAD_WAIT = 4.0  # seconds a recall waits for a loading sidecar when its client does not say (wait): each allows 7 or more
UNATTENDED_SECONDS = 60  # a host's word that it asks no one holds this long: it says it again before every call
_NAME = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
_STATUS = {"invalid": 400, "unauthorized": 401, "blocked": 403, "not_found": 404, "unknown_session": 404,
           "approval_required": 409, "changed": 409, "approval_invalid": 409, "too_large": 413,
           "internal": 500, "database_error": 500, "database_busy": 503, "stopping": 503}
_CORE_REFUSALS = {"invalid", "blocked", "approval_required", "changed"}


class Refused(Exception):
    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code, self.retryable = code, retryable


def _error(code: str, message: str, retryable: bool = False) -> tuple[int, dict]:
    return _STATUS[code], {"code": code, "message": message, "retryable": retryable, "degraded": False}


def _log_agent(agent: str) -> str:
    known = {"hermes", "hermes-desktop", "hermes-cli", "hermes-gateway", "codex", "claude-code",
             "opencode", "dsh", "antigravity", "zcode"}
    return agent if agent in known else "custom"


def _call_key(agent: str, session: str, tool: str, args: dict, call_id: str = "") -> tuple[str, str, str]:
    """One call of an agent's session as every preview of it sees it: its arguments in one canonical form."""
    exact = json.dumps([tool, args], sort_keys=True, ensure_ascii=False).encode("utf-8")
    scope = json.dumps([session if agent != "claude-code" or not call_id else "", call_id])
    return agent, scope, hashlib.sha256(exact).hexdigest()


class Service:
    """Requests to answers. handle() is the whole API; the HTTP server below only carries bytes to it."""

    def __init__(self, config: Config, token: str = ""):
        self.config, self.token = config, token
        host.journal_mode = config.values["storage"]["journal_mode"]
        host.language = config.values["approvals"]["language"]
        if config.values["storage"]["backup_before_migration"]:
            self._copy_older_store()
        self.memory = Memory(config.data_dir, engine_settings(config),
                             mapped_facts=config.values["storage"]["mapped_facts"])
        self.started = time.time()
        self.clients: dict[str, dict] = {}  # instance id -> who it is and when it was last heard
        self.approvals: dict[str, dict] = {}  # approval token -> the previewed call
        # agent -> the session of its last message. A tool call that names no session is that session's: an MCP
        # client does not pass one, and what it writes is held to what its agent was last shown.
        self._sessions: OrderedDict[str, str] = OrderedDict()
        # (agent, session) -> when its host last said it asks no one there (_unattended_report); the stale ones
        # go at the next report.
        self._unattended: dict[tuple[str, str], float] = {}
        # (agent, session, the call) -> (when, by which client instance) its host approved that very call (_grant)
        self._grant_ids = {}  # call IDs already granted, retained until expiry even after consumption
        self._granted: dict[tuple[str, str, str], list[tuple[float, str]]] = {}
        self.stopping = threading.Event()
        self.on_stop = lambda: None
        self.models = None  # the sidecar process this service started, if it runs one
        self.semantic = {"state": "off"}  # sidecar.state() as look() last saw it
        self.late, self.replies = turn_recall.Late(), turn_recall.Replies()
        self._indexed = None  # the index counts look() last asked the sidecar to catch up from
        self._guard = threading.Lock()
        self._active = time.monotonic()
        self._in_flight = 0
        self._routes = [
            ("GET", r"/v1/health", self._health), ("GET", r"/v1/stats", self._stats),
            ("GET", r"/v1/diagnostics", self._diagnostics), ("GET", r"/v1/tools", self._tools),
            ("GET", r"/v1/system-prompt", lambda _request: {"block": self.memory.system_prompt()}),
            ("POST", r"/v1/sessions/connect", self._connect), ("POST", r"/v1/sessions/heartbeat", self._heartbeat),
            ("DELETE", r"/v1/sessions/(?P<instance>[^/]+)", self._disconnect),
            ("POST", r"/v1/recall", self._recall), ("POST", r"/v1/updates", self._updates),
            ("POST", r"/v1/replied", self._replied), ("POST", r"/v1/compacted", self._compacted),
            ("POST", r"/v1/near", self._near), ("GET", r"/v1/daily/facts", self._to_tidy),
            ("POST", r"/v1/daily/list", self._list),
            ("POST", r"/v1/tools/call", self._call),
            ("POST", r"/v1/approvals/preview", self._preview), ("POST", r"/v1/approvals/execute", self._execute),
            ("POST", r"/v1/approvals/leave", self._leave), ("GET", r"/v1/approvals/left", self._left),
            ("POST", r"/v1/approvals/decide", self._decide),
            ("POST", r"/v1/sessions/unattended", self._unattended_report),
            ("POST", r"/v1/approvals/grant(?:/(?P<call_id>[A-Za-z0-9_.:-]{1,128}))?", self._grant),
            ("POST", r"/v1/service/stop", self._stop),
        ]
        from . import manage

        self._routes += manage.routes(self, Refused)

    def _copy_older_store(self) -> None:
        """The engine brings an older store up to its own layout on opening it: a copy of the file as it is comes first."""
        config = self.config
        try:
            copied = backup.before_upgrade(config.file(config.values["storage"]["database"]), config.data_dir / "backups",
                                           host.import_provider_module("holographic.store").MemoryStore)
        except (OSError, RuntimeError, sqlite3.Error) as exc:
            raise RuntimeError("The store's layout is older than this version's and could not be copied before it changes "
                               f"({lifecycle.failed(exc)}). storage.backup_before_migration = false opens it without a copy.") from exc
        if copied:
            LOG.info("the store's layout is older than this version's: copied to %s first", Path(copied["backup"]).name)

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
            if getattr(exc, "sqlite_errorcode", 0) & 255 in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                return _error("database_busy", "The fact store is busy. Retry after the other transaction finishes.", True)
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
            connected = self.clients.get(request["instance"])
            if connected:
                if request["agent"] and connected["agent"] != request["agent"]:
                    raise Refused("unauthorized", "This client belongs to another agent.")
                connected["seen"] = self._active
            self._in_flight += 1
        try:
            return route(request)
        finally:
            with self._guard:
                self._in_flight -= 1
                self._active = time.monotonic()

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
            connected = self.clients.get(request["instance"])
            if connected and connected["agent"] != request["agent"]:
                raise Refused("unauthorized", "This client belongs to another agent.")
            self.clients[request["instance"]] = {
                "agent": request["agent"], "version": request["version"][:64], "capabilities": capabilities[:32],
                "connected": time.time(), "seen": time.monotonic()}
        life = self.config.values["lifecycle"]
        LOG.info("connect agent=%s", _log_agent(request["agent"]))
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
            LOG.info("disconnect agent=%s", _log_agent(gone["agent"]))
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
                    LOG.info("expired agent=%s", _log_agent(client["agent"]))
            for token, approval in list(self.approvals.items()):
                if now >= approval["until"]:
                    del self.approvals[token]
            self._expire_modes(now)
            self.replies.expire(now), self.late.expire(now), self.memory.acting.expire(now), self.memory.deeper.expire(now)
            waiting = any(one.get("left") for one in self.approvals.values())  # the person may close the agent to answer
            return not (self._in_flight or self.clients or waiting) and now - self._active >= life["idle_seconds"]

    def _expire_modes(self, now: float) -> None:
        self._unattended = {k: t for k, t in self._unattended.items() if now - t < UNATTENDED_SECONDS}
        self._granted = {k: fresh for k, grants in self._granted.items()
                         if (fresh := [g for g in grants if now < g[0]])}
        self._grant_ids = {k: expiry for k, expiry in self._grant_ids.items() if now < expiry}

    def look(self) -> None:
        """See how the semantic sidecar is doing. Off the request path: one that is loading takes the whole probe."""
        seen = sidecar.state(self.config, self.models)
        if seen["state"] != self.semantic["state"]:
            LOG.info("semantic state=%s", seen["state"])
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

    def _await_judge(self, seconds) -> None:
        """Hold a recall while the sidecar loads its models, for as long as the client said that it can wait: less by what the
        lookup may take longer than the one that clients keep time for."""
        if type(seconds) not in (int, float) or not 0 <= seconds <= 30:
            raise Refused("invalid", "wait must be a number of seconds from 0 to 30.")
        ends = time.monotonic() + seconds - (sidecar.judge_floor(self.config) - sidecar.JUDGE_FLOOR_MS) / 1000
        while (self.config.values["models"]["reranker"]["enabled"] and self.semantic["state"] == "starting"
               and time.monotonic() < ends and not self.stopping.wait(0.1)):
            pass

    @staticmethod
    def _until(data: dict) -> float | None:
        """When the client stops waiting for its answer, by the seconds that it says it allows ("within"), for all that the 4B looks
        up meanwhile (time.monotonic()); what the 2B does has shorter limits, each its own. None: it does not say."""
        within = data.get("within")
        return time.monotonic() + within - ANSWER if type(within) in (int, float) and 0 < within <= 60 else None

    def _recall(self, request: dict) -> dict:
        self._need(request, "agent")
        data = request["data"]
        until = self._until(data)
        prompt, session = self._text(data, "prompt", 1 << 19, required=False), self._text(data, "session_id", 128)
        turn = self._text(data, "turn_id", 128, required=False)  # the turn this message opens, where the host says
        before = data.get("before")  # the agent's reply it answers, where the host has it; the recall goes on without
        before = before if isinstance(before, str) and len(before) <= 1 << 19 else ""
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
        # of the message: whether it may be a password, and whether its host could not hand in what it answers
        judged = {"unheard": True} if data.get("unheard") is True else {}
        if source in ("person", "unverified"):  # whose message an agent's calls without a session belong to
            with self._guard:
                self._sessions[request["agent"]] = session
                self._sessions.move_to_end(request["agent"])
                if len(self._sessions) > 256:
                    self._sessions.popitem(last=False)
            # From the host's hook at the end of the turn before. Taken by a message that asks for nothing too: the next
            # one does not answer it, and a turn that is broken off leaves no newer one.
            held, wanted = self.replies.take((request["agent"], session), turn)
            if not before:  # else it is whole, and the core judges by it
                judged["private"] = bool(wanted) and self.memory.hands_over(prompt, wanted)
                before = "" if judged["private"] else held
        found = nothing()
        # prefiltered: the host already left out greetings and bare confirmations by its own rule (Hermes does)
        skip = self.config.values["recall"]["trivial_prompts"] == "skip" and data.get("prefiltered") is not True
        asks = bool(prompt.strip()) and not (skip and is_trivial(prompt))
        if self.config.values["recall"]["enabled"]:
            if source in ("person", "unverified", "explicit") and asks:
                self._await_judge(data.get("wait", LOAD_WAIT))
            try:
                found = self.memory.recall(prompt, agent=request["agent"], session_id=session, source=source,
                                           skip_trivial=skip, turn_id=turn, before=before, until=until, **judged)
            except sqlite3.DatabaseError:
                raise
            except Exception as exc:  # noqa: BLE001 - a failed recall must not fail the user's turn
                LOG.warning("recall failed (%s)", lifecycle.failed(exc))
                found.update(degraded=True, degraded_reason="error")
        if (found["degraded_reason"] == "unavailable"
                and self.semantic["state"] in ("starting", "failed", "foreign", "incompatible")):
            found["degraded_reason"] = self.semantic["state"]  # why it is unavailable
        failed = found["stages"]["judge"] == "failed" or found["degraded_reason"] == "error"
        late = failed and source in ("person", "unverified") and found["degraded_reason"] in turn_recall.WAITS
        if late:
            # not with the reply where time ran out: reading it is what the lookup can spare. The 4B's ran out for what it
            # had to read for others before, as a rule, and a message like "the second one" is nothing without it
            keeps = found["degraded_reason"] == "starting" or self.memory.slow_judge
            self.late.hold((request["agent"], session), [prompt, before if keeps else "", judged])
        elif source in ("person", "unverified") and asks and not found.get("steered"):
            self.late.drop((request["agent"], session))  # a new message; a bare "go on" leaves the last one's
        if failed:
            model, person = turn_recall.told(found["degraded_reason"], host.get_language(), source == "explicit", late)
            found.update({key: "\n\n".join(filter(None, [found[key], model])) for key in ("context", "block")},
                         indicator=person)
        # reminded, and the added lines of _call: the diagnostics' saving counts start over with every run of the service
        LOG.info("recall id=%s agent=%s source=%s count=%d degraded=%s reminded=%s ms=%d%s", recall_id,
                 _log_agent(request["agent"]), source if source in ("person", "unverified", "explicit", "background",
                     "unverified-refused") else "unknown", found["count"], found["degraded_reason"] or "no",
                 found["reminded"] or "no", (time.perf_counter() - started) * 1000,
                 " steered" if found.get("steered") else " refused" if found.get("refused") else "")
        return {**found, "recall_id": recall_id, **({"acts": True} if self.config.values["recall"]["enabled"] and self.memory.hears_acts() else {})}

    def _replied(self, request: dict) -> dict:
        """The end of a turn, from a host whose hook has the agent's last reply: held for the session's next message, and
        of it only what that message is looked up with. Nothing of a turn (turn_id) that a later message has followed."""
        self._need(request, "agent")
        self._partition(request["data"])
        session, turn = self._text(request["data"], "session_id", 128), self._text(request["data"], "turn_id", 128, required=False)
        reply, recall = self._text(request["data"], "reply", 1 << 19, required=False), self.config.values["recall"]
        # these hosts do not say who opens a turn: where such turns are refused, no message would take it
        kept = self.memory.reply_kept(reply) if reply and recall["enabled"] and recall["unverified_turns"] == "recall" else ""
        return {"held": self.replies.hold((request["agent"], session), kept, turn, self.memory.wants_password(reply) if reply else 0)}

    def _compacted(self, request: dict) -> dict:
        """The host has put a summary in the place of what the session had read: what memory had given its last turns, for
        the host to put before the model again."""
        self._need(request, "agent")
        data, recall = request["data"], self.config.values["recall"]
        self._partition(data)
        session, was = self._text(data, "session_id", 128), self._text(data, "was", 128, required=False)
        held = data.get("held", [])
        if not isinstance(held, list) or len(held) > 64 or any(type(fact) is not int for fact in held):
            raise Refused("invalid", "held must be a list of fact numbers.")
        source = self._text(data, "source", 16, required=False)
        if not recall["enabled"] or (recall["unverified_turns"] != "recall" and source != "person"):
            return nothing()
        try:
            found = self.memory.compacted(agent=request["agent"], session_id=session, was=was, held=held,
                                          standing=data.get("standing") is not False)
        except sqlite3.DatabaseError:
            raise
        except Exception as exc:  # noqa: BLE001 - as _recall's: the session goes on without it
            LOG.warning("giving again failed (%s)", lifecycle.failed(exc))
            return nothing()
        LOG.info("given again after a compaction agent=%s count=%d%s", _log_agent(request["agent"]), found["count"],
                 " busy" if found.get("busy") else "")
        return found

    def _updates(self, request: dict) -> dict:
        """In the middle of a turn: what changed among the facts recalled for the session's latest message. With the
        turn_id of the tool's turn (Codex): nothing for a turn that is not the session's own, a subagent's."""
        self._need(request, "agent")
        self._partition(request["data"])
        wrote = request["data"].get("wrote", [])  # the files that tool wrote, where the host's hook says (client.wrote)
        if not isinstance(wrote, list) or not all(isinstance(path, str) and len(path) <= 1024 for path in wrote):
            raise Refused("invalid", "wrote must be a list of file paths.")
        agent, session = request["agent"], self._text(request["data"], "session_id", 128)
        turn = self._text(request["data"], "turn_id", 128, required=False)
        doing, until = request["data"].get("doing"), self._until(request["data"])  # what that tool was given, where the hook says (client.doing)
        doing = doing if isinstance(doing, str) and len(doing) <= 4096 and self.config.values["recall"]["enabled"] else ""
        if request["data"].get("later") is True:  # a hook that can give the model nothing now: its host asks before the next model call
            self.memory.act_later(doing, agent=agent, session_id=session, wrote=wrote[:16])
            return {"notice": "", "fact_ids": []}
        found = self.memory.updates(agent=agent, session_id=session, turn_id=turn, wrote=wrote[:16])
        if found["fact_ids"]:
            LOG.info("updates agent=%s count=%d", _log_agent(agent), len(found["fact_ids"]))
        late = self.late.look((agent, session), self.semantic["state"] == "starting",
                              lambda held: self._recall_late(held, agent, session, turn, until))
        if late:
            LOG.info("late recall agent=%s count=%d degraded=%s", _log_agent(agent), late["count"],
                     late["degraded_reason"] or "no")
            return self._with(found, turn_recall.arrived(late, host.get_language()), late)
        if not self.config.values["recall"]["enabled"]:
            return found
        if request["data"].get("subagent") is not True:  # its parent would not see it, nor be given it again
            deeper = self._recalled_beside("deeper look", self.memory.looked_deeper, agent=agent, session_id=session, turn_id=turn)
            found = self._with(found, turn_recall.looked_deeper(deeper), deeper)
        if doing:
            beside = self._recalled_beside("recall while acting", self.memory.while_acting, doing, agent=agent,
                                           raises=sqlite3.DatabaseError, session_id=session, turn_id=turn, changes=bool(wrote), until=until)
            found = self._with(found, turn_recall.beside(beside), beside)
        acted = self._recalled_beside("recall while acting", self.memory.acted, agent=agent, session_id=session)  # told of with "later"
        return self._with(found, turn_recall.beside(acted), acted)

    @staticmethod
    def _with(found: dict, said: str, more: dict) -> dict:
        """What a tool's result is given, with what else was recalled for its turn."""
        return {"notice": "\n\n".join(filter(None, [found["notice"], said])),
                "fact_ids": list(dict.fromkeys([*found["fact_ids"], *more["fact_ids"]]))}

    def _recall_late(self, held: list, agent: str, session: str, turn: str, until: float | None) -> dict:
        try:
            found = self.memory.recall(held[0], agent=agent, session_id=session, source="person", turn_id=turn, late=True,
                                       before=held[1], until=until, **held[2])
            if found["degraded_reason"] == "timeout":
                held[1] = ""  # should it be tried again
            return found
        except sqlite3.DatabaseError:
            raise
        except Exception as exc:  # noqa: BLE001 - as _recall's: the tool's result goes on without it
            LOG.warning("late recall failed (%s)", lifecycle.failed(exc))
            return {**nothing(), "degraded": True, "degraded_reason": "error"}

    def _recalled_beside(self, name: str, look, *args, agent: str, raises=(), **turn) -> dict:
        try:
            found = look(*args, agent=agent, **turn)
        except raises:
            raise
        except Exception as exc:  # noqa: BLE001 - as _recall's: the word of changed facts goes on without it
            LOG.warning("%s failed (%s)", name, lifecycle.failed(exc))
            return nothing()
        if found["count"]:
            LOG.info("%s agent=%s count=%d", name, _log_agent(agent), found["count"])
        return found

    def _near(self, request: dict) -> dict:
        """The stored facts close to each of some texts, for `agents-memory-ledger daily --said`."""
        texts = request["data"].get("texts")
        if (not isinstance(texts, list) or len(texts) > 5000
                or not all(isinstance(text, str) and text.strip() and len(text) <= 2000 for text in texts)):
            raise Refused("invalid", "texts must be a list of at most 5000 strings of at most 2000 characters.")
        self._await_judge(30)
        return {"facts": self.memory.near([text for text in texts if not is_trivial(text)])}

    def _to_tidy(self, _request: dict) -> dict:
        self._await_judge(30)
        return tidy.digest(self.memory)

    def _list(self, request: dict) -> dict:
        """The daily review's answer, checked and laid out for the user."""
        return listing.show(self.memory, self._text(request["data"], "answer", 1 << 18),
                            daily.words(self.config.data_dir))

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
        try:
            args = whole(args)  # calls, previews and grants must agree on protobuf IDs and revisions such as 1.0
        except ValueError as exc:
            raise Refused("invalid", str(exc)) from None
        session = self._text(data, "session_id", 128, required=False)
        if not session:
            with self._guard:
                session = self._sessions.get(request["agent"], "")
        return self._text(data, "tool", 64), args, session

    def _call(self, request: dict) -> dict:
        self._need(request, "agent")
        tool, args, session = self._tool(request)
        out = self.memory.call(tool, args, agent=request["agent"], session_id=session)
        if tool == "fact_store" and args.get("action") == "add" and out.get("status") == "added":
            LOG.info("added agent=%s", _log_agent(request["agent"]))  # as Memory.saving counts it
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
        agent = request["agent"]
        explicit = request["data"].get("session_id", "")
        key, now = _call_key(agent, explicit, tool, args, call_id), time.monotonic()
        with self._guard:
            self._expire_modes(now)
            unattended = agent == "zcode" and bool(explicit) and (agent, explicit) in self._unattended
            grants = self._granted.get(key, [])
            spent = next((one for one in grants if one[1] != request["instance"]), None)
            if spent:
                grants.remove(spent)
                if not grants:
                    del self._granted[key]
            configured = agent in self.config.values["approvals"]["unasked_agents"]
            if agent == "claude-code":
                unasked = bool(spent and call_id and edits_fact(tool, args))
            elif agent == "zcode":
                unasked = bool(explicit and (unattended or configured) and edits_fact(tool, args))
            else:
                unasked = bool(spent or configured)
            # The native DSH plugin puts its own preview to DSH before executing it on the same instance.
            native = (agent == "dsh" and bool(explicit) and
                      re.fullmatch(r"dsh-plugin-[a-f0-9-]{36}", request["instance"]) is not None)
            self.approvals[token] = {"agent": agent, "instance": request["instance"], "tool": tool, "args": args,
                                     "session": session, "directive": directive, "until": now + seconds,
                                     "policy_until": (spent[0] if spent else now + seconds) if unasked or native else 0,
                                     "mode": (agent, explicit) if unattended and not configured else None}
        return {"required": True, "message": directive["message"], "approval_token": token,
                "expires_in": seconds, "approval_scope": directive.get("approval_scope", "once"),
                "rule_key": directive.get("rule_key", ""), **({"ask": False} if unasked else {}),
                **({"host_call_granted": True} if call_id and spent else {})}

    def _unattended_report(self, request: dict) -> dict:
        """ZCode's latest trusted mode report, for eligible edits in the session named by its transport."""
        self._need(request, "agent")
        if request["agent"] != "zcode":
            raise Refused("invalid", "This host does not report a session approval mode.")
        key, now = (request["agent"], self._text(request["data"], "session_id", 128)), time.monotonic()
        with self._guard:
            # a word older than UNATTENDED_SECONDS stands for nothing: gone, so sessions that ended leave none behind
            self._unattended = {held: said for held, said in self._unattended.items() if now - said < UNATTENDED_SECONDS}
            if request["data"].get("unattended") is True:
                self._unattended[key] = now
            else:
                self._unattended.pop(key, None)
                for approval in self.approvals.values():
                    if approval["mode"] == key:
                        approval["policy_until"] = 0
            return {"unattended": key in self._unattended}

    def _grant(self, request: dict) -> dict:
        """A host's word that it approved one call itself: OpenCode's plugin, after OpenCode's own permission prompt
        (or its auto mode) allowed it, beside the call where the model cannot write it. The same call of that
        agent's session, previewed by another client within UNATTENDED_SECONDS, is not put to anyone again (ask
        false). One grant lets one such call through."""
        self._need(request, "agent", "instance")
        tool, args, _ = self._tool(request)
        call_id = request["match"].group("call_id") or ""
        agent = request["agent"]
        explicit = request["data"].get("session_id", "")
        if call_id:
            if agent not in ("claude-code", "codex", "hermes") or (agent != "claude-code" and not explicit):
                raise Refused("invalid", "This host cannot grant this call.")
            if agent == "claude-code" and not edits_fact(tool, args):
                raise Refused("invalid", "This host grants existing fact edits only.")
        elif agent != "opencode" or not explicit:
            raise Refused("invalid", "A session grant requires an OpenCode session.")
        key, now = _call_key(agent, explicit, tool, args, call_id), time.monotonic()
        with self._guard:
            self._expire_modes(now)
            if call_id:
                identity = (agent, "" if agent == "claude-code" else explicit, call_id)
                if identity not in self._grant_ids:
                    lifetime = self.config.values["approvals"]["token_seconds"]
                    until = now + (lifetime if agent == "claude-code" else min(lifetime, UNATTENDED_SECONDS))
                    self._grant_ids[identity] = until
                    self._granted[key] = [(until, request["instance"])]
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
            now = time.monotonic()
            if (approval is None or approval["agent"] != request["agent"] or approval["instance"] != request["instance"]
                    or now >= approval["until"]):
                raise Refused("approval_invalid", "This approval is unknown, used, expired or another client's.")
            if decided_by == "host_policy":
                mode = approval["mode"]
                if now >= approval["policy_until"] or (mode and
                        now - self._unattended.get(mode, float("-inf")) >= UNATTENDED_SECONDS):
                    raise Refused("approval_invalid", "The host has no current approval for this operation.")
            del self.approvals[token]  # taken out before it runs: one token, one action
        LOG.info("approved tool=%s action=%s agent=%s decided_by=%s", approval["tool"],
                 approval["args"].get("action"), _log_agent(request["agent"]), decided_by)
        return self._ran(self.memory.call(approval["tool"], approval["args"], approval["directive"],
                                          agent=request["agent"], session_id=approval["session"]))

    def _leave(self, request: dict) -> dict:
        """Keep a previewed call for the person to answer in a terminal (approve.py): its client can ask them nothing."""
        self._need(request, "agent", "instance")
        token = self._text(request["data"], "approval_token", 128)
        with self._guard:
            asked = self.approvals.get(token)
            if asked is None or (asked["agent"], asked["instance"]) != (request["agent"], request["instance"]):
                raise Refused("approval_invalid", "This approval is unknown, used, expired or another client's.")
            left = asked.get("left") or secrets.token_hex(8)
            for other, one in list(self.approvals.items()):  # asked for again: put to the person once
                if one is not asked and one.get("left") and all(one[k] == asked[k] for k in ("agent", "tool", "args")):
                    if one["directive"] == asked["directive"]:  # what they may be reading right now
                        left = one["left"]
                    del self.approvals[other]
            asked["left"] = left
            return {"left": True, "seconds": int(asked["until"] - time.monotonic())}

    def _left(self, _request: dict) -> dict:
        now = time.monotonic()
        with self._guard:
            return {"waiting": [{"id": one["left"], "agent": one["agent"], "message": one["directive"]["message"],
                                 "seconds": int(one["until"] - now)}
                                for one in self.approvals.values() if one.get("left") and now < one["until"]]}

    def _decide(self, request: dict) -> dict:
        """The person's answer to a call that was left for them."""
        left, yes = self._text(request["data"], "id", 128), request["data"].get("approve") is True
        with self._guard:
            token = next((token for token, one in self.approvals.items() if one.get("left") == left
                          and time.monotonic() < one["until"]), None)
            if token is None:
                raise Refused("approval_invalid", "This request is no longer waiting: it expired or was answered.")
            asked = self.approvals.pop(token)
        LOG.info("%s tool=%s action=%s agent=%s decided_by=terminal", "approved" if yes else "declined", asked["tool"],
                 asked["args"].get("action"), _log_agent(asked["agent"]))
        return self._ran(self.memory.call(asked["tool"], asked["args"], asked["directive"], agent=asked["agent"],
                                          session_id=asked["session"])) if yes else {"declined": True}

    # -- what the service is ----------------------------------------------------------------------------------

    def _status(self) -> dict:
        """The store and the semantic side: what is configured (enabled, judge), whether the last recall with
        semantic work to do went without some of it (degraded), and what the sidecar can do now (state, device,
        facts_indexed, facts, judge_loaded)."""
        status = self.memory.status()
        return {**status, "semantic": {**status["semantic"], **self.semantic}}

    def _health(self, _request: dict) -> dict:
        recall = self.config.values["recall"]
        return {"ok": True, "version": __version__, "uptime_seconds": int(time.time() - self.started),
                "stopping": self.stopping.is_set(), "clients": len(self.clients),
                "acts": recall["enabled"] and self.memory.hears_acts(), "later": True,
                "transcript": recall["enabled"] and recall["antigravity_reply"] and recall["unverified_turns"] == "recall",
                **self._status()}

    def _stats(self, _request: dict) -> dict:
        return backup.stats(Path(self.memory.status()["database"]["file"]))

    def _diagnostics(self, _request: dict) -> dict:
        """For a report someone can paste: versions, settings, clients and counts. No fact text, no token."""
        source = json.loads(Path(__file__).with_name("engine").joinpath("SOURCE.json").read_text(encoding="utf-8"))
        now = time.monotonic()
        with self._guard:
            pending = len(self.approvals)
            clients = [{"agent": _log_agent(c["agent"]),
                        "version": c["version"] if re.fullmatch(r"[0-9]{1,4}(?:\.[0-9]{1,4}){1,3}", c["version"]) else "",
                        "capabilities": [v for v in c["capabilities"] if v in
                                         ("tools", "recall", "recall-hook", "approvals", "settings-page")],
                        "last_seen_seconds": round(now - c["seen"], 1)} for c in self.clients.values()]
        counters = self.memory.counters()
        added = {}
        for agent, count in counters["saving"]["added"].items():
            label = _log_agent(agent)
            added[label] = added.get(label, 0) + count
        counters["saving"]["added"] = added
        cfg = self.config.values
        models = cfg["models"]
        settings = {"storage": {"mapped_facts": cfg["storage"]["mapped_facts"],
                                "journal_mode": cfg["storage"]["journal_mode"]},
                    "recall": cfg["recall"], "lifecycle": cfg["lifecycle"],
                    "approvals": {k: cfg["approvals"][k] for k in ("language", "token_seconds", "mode")},
                    "models": {"embedding": {k: models["embedding"][k] for k in ("mode", "url")},
                               "recall": {"enabled": self.config.values["recall"]["enabled"]},
                               "reranker": {"enabled": models["reranker"]["enabled"],
                                            "configured": bool(models["reranker"]["model"])}}}
        return {"version": __version__, "python": sys.version.split()[0], "sqlite": sqlite3.sqlite_version,
                "engine": {name: {"version": s["version"], "commit": s.get("commit", "")} for name, s in source.items()},
                "data_dir": str(self.config.data_dir), "config_file": self.config.path.is_file(),
                "config": settings, "config_warnings": (["See local config for warnings."] if self.config.warnings else []),
                "clients": clients, "pending_approvals": pending, **counters,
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
        endpoint = self.path.split("?", 1)[0]
        route = next((pattern for verb, pattern, _ in self.server.service._routes
                      if verb == self.command and re.fullmatch(pattern, endpoint)), "unknown")
        LOG.info("%s %s %d %s ms=%d", self.command, route, status, payload.get("code", "-"),
                 (time.perf_counter() - started) * 1000)

    do_GET = do_POST = do_DELETE = _serve

    def log_message(self, *_args) -> None:  # the standard handler prints request lines to stderr
        pass


class _Server(ThreadingHTTPServer):
    daemon_threads = False  # server_close() waits for the requests being answered
    allow_reuse_address = False

    def server_bind(self) -> None:
        """Without HTTPServer's own look-up of the host's name, which nothing here uses: on macOS it can take half a minute."""
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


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
    full_speed()
    token_file = config.file(config.values["service"]["token_file"])
    service = server = None
    try:
        service = Service(config)
        server = _bind("127.0.0.1" if config.values["service"]["host"] == "localhost"
                       else config.values["service"]["host"], config.values["service"]["port"])
        server.service = service
        service.on_stop = server.shutdown
        service.token = lifecycle.publish(data_dir, token_file, *server.server_address[:2])
        service.models = sidecar.start(config)
        service.look()
        if config.warnings:
            LOG.warning("settings have %d warnings; see the local configuration", len(config.warnings))
            if RERANKER_RETIRED in config.warnings:  # in full: it holds nothing of the person's
                LOG.warning(RERANKER_RETIRED)
        LOG.info("started version=%s port=%d pid=%d", __version__, server.server_address[1], os.getpid())

        def watch() -> None:
            swept = 0.0
            while not service.stopping.wait(1.0):
                if not swept or time.monotonic() - swept > 3600:  # work left in the handoff box expires unused too
                    swept = time.monotonic()
                    try:
                        handoff.sweep(data_dir)
                    except Exception as exc:  # noqa: BLE001 - it waits for the next hour
                        LOG.warning("the handoff box was not cleaned (%s)", lifecycle.failed(exc))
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
