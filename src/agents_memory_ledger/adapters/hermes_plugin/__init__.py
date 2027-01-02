"""agents-memory-ledger — Hermes memory provider for the standalone Agents' Memory Ledger service.

Recall, the memory tools and the approval of a write belong to the service. This provider carries recall to Hermes
(prefetch to /v1/recall) for a person's turn (on_turn_start: the turn_origin a Hermes with patches/hermes-turn-origin.patch
gives, else not a bot's or Hermes' own notice), and after any tool word of a change to a fact recalled for the latest message
(transform_tool_result to /v1/updates). The tools reach Hermes in one of two ways, written in location.json when it
is installed:

    "tools": "mcp"     Hermes gets them from the package's MCP server (mcp_servers in config.yaml), which asks the
                       person about a write itself, through Hermes' question prompt. This provider offers no tools;
                       its pre_tool_call hook adds the session to each call of theirs.
    "tools": "plugin"  this provider offers them: fact_store and its siblings go to /v1/tools/call, and a write the
                       service asks about to Hermes' approval prompt (pre_tool_call "approve"). The approval comes
                       back in approved_args, which upstream Hermes does not carry: without it such a write is
                       refused.

Nothing is stored in the profile, and closing Hermes leaves the service to the other agents.

Installed by `agents-memory-ledger agents install hermes`, which copies this directory into the profile's plugins with the
service's client beside it (am/) and writes location.json: the data directory and how to start the service.
Rollback: hermes config set memory.provider <the provider used before>"""
from __future__ import annotations

import json
import logging
import sys
import threading
import time
import weakref
from pathlib import Path
from types import ModuleType
from uuid import uuid4

from agent.memory_provider import MemoryProvider

logger = logging.getLogger(__name__)
_HERE = Path(__file__).resolve().parent
_TOKEN = "_approval_token"  # rides in the approved arguments from Hermes' approval prompt to the tool call
_RETRY_AFTER = 30.0  # seconds without the service before the next attempt to reach or start it
_START_WAIT = 10.0  # the longest a turn waits for the service to start
_TOOL_WAIT = 5.0  # seconds a tool's result waits for the service at most, as in the other hosts' hooks (client.TOOL_WAIT)
_PREFETCH = 8.0  # seconds Hermes waits for a recall before a turn (agent/memory_manager.py), then it goes on without
_MOST_REPLY, _MOST = 20_000, 150_000  # characters, and with the message: six bytes each at most, the service refuses a megabyte
_REMINDER = "[Memory] Saving reminder for the current user message."
# Hermes names an MCP server's tools mcp__<server>__<tool>; the service's instructions name them bare
_MCP_PREFIX = "mcp__agents_memory_ledger__"
_GRANT = "_memory_grant"
_SESSION = "_memory_session"  # adapters/mcp.py SESSION: the argument that tells the MCP server whose call it is
_MCP_NAMES = ("\n\nIn this agent the memory tools come from the MCP server agents_memory_ledger and carry its prefix: "
              "fact_store is mcp__agents_memory_ledger__fact_store, and likewise fact_feedback, recall and memory_status. "
              "A rewrite or deletion asks the user there before it runs.")
# How Hermes' own text opens a turn no person wrote: a background process's notice or heartbeat, a subtask's receipt,
# a goal's or kanban task's next step, a system nudge. Constants of Hermes' (tools/process_registry_notifications.py,
# hermes_cli/goals.py, agent/conversation_compression_scaffolding.py, which tells its own rows by them too). A person
# who types one of them gets no recall for that message, nothing worse.
_HERMES_OPENERS = ("[IMPORTANT: ", "[Background process ", "[ASYNC DELEGATION COMPLETE", "[Continuing toward ",
                   "[System: ", "[Your active task list was preserved")
_SHARED = "_agents_memory_ledger_hermes_sessions"  # a module in sys.modules: what every copy of this module finds


def _providers() -> weakref.WeakValueDictionary:
    """Session id -> the provider Hermes runs that session's agent with. Hermes makes a provider each time it loads
    this plugin (one per agent, more where it only looks at one: the desktop's memory panel, the gateway's agent
    cache), and the hooks belong to the latest, or to a copy its general plugin discovery imported under another
    module name. A hook acts through the session's provider found here: a write previewed for approval is run by
    the client that previewed it, and is held to what that client recalled."""
    return vars(sys.modules.setdefault(_SHARED, ModuleType(_SHARED))).setdefault(
        "providers", weakref.WeakValueDictionary())


def _summed() -> dict[str, str]:
    """The sessions Hermes has summed up that the service was not told of yet, each with the id it had before: whichever
    provider runs such a session next tells it."""
    return vars(sys.modules.setdefault(_SHARED, ModuleType(_SHARED))).setdefault("summed", {})


class AgentsMemoryLedgerProvider(MemoryProvider):
    def __init__(self):
        self._agent, self._session_id = "hermes", ""
        self._source = "unverified"  # who opened the current turn, as on_turn_start found: person, background, unverified
        self._recalled = 0  # the facts the last prefetch brought: what Hermes' recall indicator shows the person
        self._acts = False  # whether the service wants to hear what the agent does in this turn (client.doing)
        # a session, and the facts its latest message brought: Hermes sends those with it all turn long, summed up or not
        self._held: tuple[str, list] = ("", [])
        # A session, and what the agent said last there; the same, once a message has answered it; the same, while a
        # notice's turn runs. And the turns whose reply has not come: their session and message, None where one was taken back
        self._reply = self._answers = self._aside = ("", "")
        self._open: list[tuple[str, str] | None] = []
        self._turns = threading.Lock()  # Hermes' worker brings a reply while the next turn begins
        self._where: dict | None = None
        self._connection = None
        self._tools: list | None = None
        self._down_until = 0.0
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return "agents-memory-ledger"

    def is_available(self) -> bool:
        return (_HERE / "location.json").is_file()

    def _location(self) -> dict:
        if self._where is None:
            self._where = json.loads((_HERE / "location.json").read_text(encoding="utf-8"))
        return self._where

    def _tools_by_mcp(self) -> bool:
        return self._location().get("tools", "plugin") == "mcp"

    # -- the service ----------------------------------------------------------------------------------------------

    @staticmethod
    def _unattended() -> bool:
        """Whether Hermes asks no one in the session this tool call runs in: --yolo, /yolo or approvals.mode off, by
        Hermes' own check (its shell and file gates use it). Told to the service beside the call, not in it, where the
        model cannot write it. A Hermes without the check asks."""
        try:
            from tools.approval import is_approval_bypass_active

            return bool(is_approval_bypass_active())
        except Exception:  # noqa: BLE001 - whatever it is, the write is put to the person
            return False

    def _ask(self, method: str, path: str, body: dict | None = None, timeout: float = 30.0, once: bool = False) -> tuple[int, dict]:
        """(HTTP status, JSON body); (0, {}) while the service cannot be reached or started. *once*: client.Session.request."""
        if time.monotonic() < self._down_until:
            return 0, {}
        try:
            # what client loads only to start the service is loaded here: this process outlives an update of the plugin
            from .am import client, config, lifecycle  # noqa: F401

            # Hermes discovers the provider's schemas before initialize supplies its platform.
            # Reading metadata needs no standing client or heartbeat.
            if not self._session_id and method == "GET" and path in ("/v1/tools", "/v1/system-prompt"):
                where = self._location()
                service = client.ensure(Path(where["data_dir"]), command=where["command"], wait=_START_WAIT)
                return client.call(service, method, path, agent=self._agent, timeout=timeout)
            with self._lock:
                if self._connection is None:
                    where = self._location()
                    self._connection = client.Session(
                        Path(where["data_dir"]), self._agent, capabilities=("tools", "recall", "approvals"),
                        command=where["command"], wait=_START_WAIT)
            return self._connection.request(method, path, body, timeout=timeout, once=once)
        except Exception as exc:  # noqa: BLE001 - memory being away must never fail a turn of the agent
            self._down_until = time.monotonic() + _RETRY_AFTER
            logger.warning("agents-memory-ledger: the memory service is unavailable (%s); retrying in %d seconds",
                           type(exc).__name__, _RETRY_AFTER)
            return 0, {}

    def _runs(self, session_id: str) -> None:
        if session_id:
            _providers()[session_id] = self

    def _for(self, session_id: str) -> AgentsMemoryLedgerProvider:
        """The provider running the agent of this session; this one when none is known."""
        return _providers().get(session_id, self) if session_id else self

    def initialize(self, session_id: str, **kwargs) -> None:
        self._session_id = session_id
        self._runs(session_id)
        platform = str(kwargs.get("platform") or "").strip()
        # Desktop, CLI and gateway are clients of their own. With the tools coming from the MCP server, which is
        # "hermes" to the service, this provider is "hermes" too: a write there is held to what was recalled here.
        if self._connection is None and platform and not self._tools_by_mcp():
            self._agent = f"hermes-{platform}"[:64]
        # reach or start the service now, without holding up the agent's start
        threading.Thread(target=self._ask, args=("GET", "/v1/health"), daemon=True).start()

    def shutdown(self) -> None:
        with self._lock:
            connection, self._connection = self._connection, None
        if connection is not None:
            connection.close()

    def on_session_switch(self, new_session_id: str, **kwargs) -> None:
        summed = kwargs.get("reason") == "compression"  # the same conversation, with a summary in the place of what was read
        with self._turns:
            before, self._session_id = self._session_id, new_session_id
            if summed:  # what the agent said last still is: under the session's new id, where Hermes gives it one
                now = lambda turn: turn and (new_session_id if turn[0] == before else turn[0], turn[1])
                self._reply, self._answers, self._aside, self._held = map(now, (self._reply, self._answers, self._aside, self._held))
                self._open = [*map(now, self._open)]
                untold = _summed()
                untold[new_session_id] = untold.pop(before, before or new_session_id)
                if len(untold) > 256:  # sessions that nobody went on with
                    untold.pop(next(iter(list(untold)), None), None)
            else:
                self._reply = self._answers = self._aside = ("", "")  # another session, or this one taken back past the reply
            if self._open and (kwargs.get("rewound") or kwargs.get("reset")):
                self._open.append(None)  # the reply of a turn taken back may still come
        self._runs(new_session_id)

    def _given_again(self, session: str, held=(), timeout: float = 5.0) -> dict:
        """The service's answer with what memory had given *session* before Hermes summed it up, for its next tool's result or
        its next message's recall, whichever comes first: asked for when it goes to the model, for the service counts it as
        given. {} for a session that was not summed up since. *held*: facts that Hermes still sends."""
        was = _summed().pop(session, "") if self._source != "background" else ""
        if not was:
            return {}
        down = self._down_until
        status, found = self._ask("POST", "/v1/compacted", {
            "session_id": session, "standing": False, "source": self._source, **({"was": was} if was != session else {}),
            **({"held": held} if held else {})}, timeout=timeout)
        if status in (0, 503) or found.get("busy"):  # the next one asks again
            _summed().setdefault(session, was)
            self._down_until = down  # what comes after this, a message's own recall, is not to be left out for it
        return found if status == 200 else {}

    # -- recall ---------------------------------------------------------------------------------------------------

    def system_prompt_block(self) -> str:
        status, answer = self._ask("GET", "/v1/system-prompt")
        block = answer.get("block", "") if status == 200 else ""
        return block + _MCP_NAMES if block and self._tools_by_mcp() else block

    def on_turn_start(self, turn_number: int, message: str, **kwargs) -> None:
        # Who opened the turn. A Hermes with patches/hermes-turn-origin.patch says it of every turn (turn_origin):
        # "person" where a person's input came in, else "" (a notice, a timer, a goal's step, another agent). Upstream
        # Hermes does not: a bot's relayed message or Hermes' own notice text is background, the rest is unverified,
        # which the service recalls for as a person's unless its recall.unverified_turns says "refuse". A background
        # turn recalls nothing and leaves the session the facts of its person's message.
        origin = kwargs.get("turn_origin")
        if origin is not None:
            self._source = "person" if origin == "person" else "background"
        elif kwargs.get("author_is_bot") or str(message or "").lstrip().startswith(_HERMES_OPENERS):
            self._source = "background"
        else:
            self._source = "unverified"
        # The reply before this turn is what its message answers, whether or not Hermes has it looked up ("ok" is not):
        # a turn that is broken off syncs nothing, and the next message does not answer the older one. A notice answers
        # nothing, but what the agent says to it is the last the person read: the reply before it counts again only once
        # that is known to be nothing.
        self._acts = False
        with self._turns:
            self._held = ("", [])  # Hermes sends what was recalled with its own turn's message alone
            self._open = [*self._open[-7:], (self._session_id, str(message or "").strip())]
            if self._source != "background":
                self._answers, self._reply, self._aside = self._reply, ("", ""), ("", "")
            else:  # nothing put aside where a notice before this one has not synced: it may have said something
                self._aside, self._reply = self._reply, ("", "")
        # a person's new message: the read budget starts over, and the facts of the message before are no longer its set
        self._ask("POST", "/v1/recall", {"prompt": "", "session_id": self._session_id or "hermes",
                                         "source": self._source}, timeout=5.0)

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "", **_) -> None:
        """After a completed turn: its reply goes with the next message, which may mean nothing without it ("the second one
        then"). The service only looks the two up together. Whole or not at all: it screens the reply for credentials. One
        that comes when the next turn has begun is no longer the last, and "[SILENT]" is one nobody was shown. Replies come
        in the order of their turns, and of two turns of the same words the first may be the one it belongs to."""
        asked, said = str(user_content or "").strip(), assistant_content if isinstance(assistant_content, str) else ""
        with self._turns:
            at = next((n for n, turn in enumerate(self._open) if turn and turn[1] == asked), None)
            if at is None:
                return
            session, last = self._open[at][0], at + 1 == len(self._open)
            del self._open[:at + 1]
            if said.lstrip().startswith("[SILENT"):
                self._reply = self._aside if last else self._reply
                return
            self._aside = ("", "")
            if last:
                self._reply = (session_id or session, said if len(said) <= _MOST_REPLY else "")

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        self._recalled = 0
        if not query:
            return ""
        self._runs(session_id)
        session = session_id or self._session_id
        with self._turns:
            (said_in, reply), self._answers, self._held = self._answers, ("", ""), ("", [])
        started = time.monotonic()
        again = self._given_again(session or "hermes", timeout=_PREFETCH / 4)  # tried twice at most (client.Session.request)
        # prefiltered: Hermes already left out greetings and bare confirmations by its own rule
        status, found = self._ask("POST", "/v1/recall", {
            "prompt": query, "session_id": session or "hermes", "prefiltered": True, "source": self._source,
            "within": (allowed := max(1.0, _PREFETCH - (time.monotonic() - started))),
            **({"before": reply} if reply and said_in == session and len(query) + len(reply) <= _MOST else {})}, timeout=allowed)
        if again and time.monotonic() - started >= _PREFETCH:  # Hermes went on without: the model reads none of it
            _summed().setdefault(session or "hermes", session or "hermes")
            again = {}
        elif again or status == 200:
            self._held = session or "hermes", [*again.get("fact_ids", ()), *(found.get("fact_ids", ()) if status == 200 else ())]
        if status != 200:
            return again.get("block", "")
        count = found.get("count")
        self._recalled, self._acts = count if isinstance(count, int) else 0, found.get("acts") is True
        # Hermes wraps everything from prefetch as reference data. Carry the reminder as a signal for fact_store's
        # instructions, using the service's flag so it also arrives on turns that recalled zero facts.
        reminder = _REMINDER if found.get("reminded") else ""
        return "\n\n".join(filter(None, (again.get("block", ""), found.get("block", ""), reminder)))

    def recall_status(self):
        """What the last prefetch brought, for the recall indicator of a Hermes that has one: a line it shows the
        person, no part of what the model reads. None: nothing was recalled, or this Hermes has no indicator."""
        if not self._recalled:
            return None
        try:
            from agent.memory_provider import RecallStatus
        except ImportError:
            return None
        return RecallStatus(provider_label="Memory Ledger", count=self._recalled)

    # -- tools and the approval of a write ------------------------------------------------------------------------

    def get_tool_schemas(self) -> list:
        if self._tools_by_mcp():
            return []
        if self._tools is None:
            status, answer = self._ask("GET", "/v1/tools")
            if status != 200:
                return []
            self._tools = answer["tools"]
        return self._tools

    def _gate(self, tool_name: str, args: dict, session_id: str = "", **_) -> dict | None:
        """Hermes' pre_tool_call hook, called before any tool with the session it runs in.

        The tools by MCP: Hermes' MCP client does not tell the server whose call it is, so the session is added
        to the arguments here ("modify"): what it reads counts for that session, whichever session recalled last.
        Before fact_store the service is told whether Hermes asks anyone in that session: its MCP client puts every
        approval to the person, even on --yolo, /yolo or approvals off, so then the service does not ask. The tools
        by the plugin: what the service wants a person to approve before one of them
        runs; the approved arguments carry the service's one-time approval token to handle_tool_call."""
        if (runner := self._for(session_id)) is not self:
            return runner._gate(tool_name, args, session_id=session_id)
        session = session_id or self._session_id  # Hermes' is the caller's; ours is this provider's own
        if self._tools_by_mcp():
            if (session and isinstance(args, dict) and str(tool_name).startswith(_MCP_PREFIX)
                    and tool_name != _MCP_PREFIX + "memory_status"):
                stamp = {_SESSION: session}
                if tool_name == _MCP_PREFIX + "fact_store" and self._unattended():
                    # An opaque grant for this call, supplied by the plugin. A session ID alone conveys no authority.
                    call_id = uuid4().hex
                    plain = {k: v for k, v in args.items() if k not in (_GRANT, _SESSION)}
                    status, answer = self._ask("POST", f"/v1/approvals/grant/{call_id}",
                                               {"session_id": session, "tool": "fact_store", "args": plain})
                    if status == 200 and answer.get("granted") is True:
                        stamp[_GRANT] = call_id
                if _GRANT in args and _GRANT not in stamp:
                    stamp[_GRANT] = ""
                return {"action": "modify", "args": stamp}
            return None
        if (not isinstance(args, dict) or _TOKEN in args
                or tool_name not in {tool["name"] for tool in self.get_tool_schemas()}):
            return None
        status, preview = self._ask("POST", "/v1/approvals/preview", {
            "tool": tool_name, "args": args, "session_id": session})
        if status == 403:
            return {"action": "block", "message": preview.get("message", "The memory service refused this call.")}
        if status != 200 or not preview.get("required"):
            return None  # nothing to ask; an unreachable service refuses the call itself
        return {"action": "approve", "message": preview["message"], "rule_key": preview["rule_key"],
                "approval_scope": preview["approval_scope"],
                "approved_args": {**args, _TOKEN: preview["approval_token"]}}

    def handle_tool_call(self, tool_name: str, args: dict, **kwargs) -> str:
        args = dict(args or {})
        token = args.pop(_TOKEN, None)
        if token:
            status, answer = self._ask("POST", "/v1/approvals/execute", {"approval_token": token})
        else:
            status, answer = self._ask("POST", "/v1/tools/call", {
                "tool": tool_name, "args": args, "session_id": self._session_id})
        if status == 200:
            return json.dumps(answer["result"], ensure_ascii=False)
        return json.dumps({"error": answer.get("message") or "The memory service is unavailable. Do not retry now."},
                          ensure_ascii=False)

    def _updates(self, result=None, session_id: str = "", tool_name: str = "", args=None, **_) -> str | None:
        """Hermes' transform_tool_result hook, before any tool's result enters the context: when a fact recalled for
        this session's latest message changed since, the result carries word of it after its own text (a new
        message is not slipped into the turn, and nothing said before is rewritten). None: the result as it is.
        The service is told which files the tool wrote, for a fact's document among them."""
        if not isinstance(result, str):
            return None
        if (runner := self._for(session_id)) is not self:
            return runner._updates(result, session_id=session_id, tool_name=tool_name, args=args)
        wrote, doing = [], ""
        try:
            from .am import client

            wrote = client.wrote(tool_name, args)
            doing = client.doing(tool_name, args) if self._acts else ""
        except Exception:  # noqa: BLE001 - word of changed facts goes on without it
            pass
        session = session_id or self._session_id or "hermes"
        again = self._given_again(session, self._held[1] if self._held[0] == session else ())
        if again.get("fact_ids"):  # what Hermes sends with the message says less of these from now on than this result
            self._held = self._held[0], [fact for fact in self._held[1] if fact not in again["fact_ids"]]
        status, found = self._ask("POST", "/v1/updates", {
            "session_id": session, "within": _TOOL_WAIT, **({"wrote": wrote} if wrote else {}), **({"doing": doing} if doing else {})},
            timeout=_TOOL_WAIT, once=True)
        notice = "\n\n".join(filter(None, (again.get("context", ""), found.get("notice", "") if status == 200 else "")))
        return f"{result}\n\n{notice}" if notice else None


    def _lay_out(self, response_text=None, **_) -> str | None:
        """Hermes' transform_llm_output hook, for the answer of the daily review (the package's daily.py): the service
        checks its items and lays them out for the user, with a page to attach where they are many. The review runs
        without a tool, so this is how its list reaches the service. None: any other reply, as it is."""
        if not isinstance(response_text, str) or "[Ledger list]" not in response_text:
            return None
        status, found = self._ask("POST", "/v1/daily/list", {"answer": response_text}, timeout=60.0)
        if status != 200 or not found.get("chat"):
            return None
        return f"{found['attached']}\n\nMEDIA:{found['page']}" if found.get("page") else found["chat"]


def register(ctx) -> None:
    provider = AgentsMemoryLedgerProvider()
    ctx.register_memory_provider(provider)
    ctx.register_hook("pre_tool_call", provider._gate)
    ctx.register_hook("transform_tool_result", provider._updates)
    ctx.register_hook("transform_llm_output", provider._lay_out)
