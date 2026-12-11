"""How each host's MCP client is asked about a write, and when the host's own word stands for the person's: the
session a host names in a call's _meta, the form its client shows, what a preview carries of the host's approval, and
whatever else one host needs (ZCode's note and its one prompt per turn). adapters/mcp.py asks the rules of its --agent.

A write's approval is a form. Codex shows one without a field as accept/decline, and under approval policy never puts
it to no one: it accepts one by itself only when it counts the server's sandbox as full disk write, else declines
(codex-rs/codex-mcp/src/elicitation.rs, 0.171.0; its "full access" on Windows declined). So a call its PreToolUse hook
command grants under policy never runs unasked. Hermes asks the form as a yes/no question
(tools/mcp_elicitation_form.py, ask_consent) under every setting: when it asks no one, its plugin says so to the service
instead (preview "ask"). Any other client gets one required yes/no field and approves only with yes: OpenCode 2 accepts
a form without a field unshown (packages/core/src/mcp/index.ts, 2.4.3)."""
from __future__ import annotations

import hashlib
import json

from . import edits_fact

APPROVE = "approve"  # the key of the one question a write's approval asks on MCP 2026-07-28
CONFIRM_FORM = {"type": "object", "properties": {}}
ASK_FORM = {"type": "object", "properties": {APPROVE: {"type": "boolean", "title": "Approve"}}, "required": [APPROVE]}
OPENCODE_SESSION = "ai.opencode/sessionID"  # OpenCode 2 names the session in every call's _meta itself
CODEX_SESSION = "sessionId"  # so does Codex: the session id of its hooks (codex-rs/core/src/mcp_tool_call.rs)
ZCODE_CONTEXT = "com.zcode/request-context"  # ZCode's MCP transport supplies the session and turn, not the model
_REMEMBERED = 1024  # ZCode's prompts and pending approvals held per MCP process; none is persisted
# ZCode draws the required field beside an Accept button that approves nothing when no choice is made; in the
# approvals.language of the service's own approval words
_ZCODE_NOTE = {"en": "Only choosing Yes runs it; pressing Accept without a choice does not.",
               "zh": "只有选择『是』才会执行；未选择直接点『接受』不会执行。"}


class Host:
    """Default to a required yes/no field. Only the service can authorize unattended execution."""
    form = ASK_FORM

    def __init__(self):
        self._pending: dict[str, None] = {}

    def session(self, meta: dict):
        """The session the host names in a call's _meta, the same id its hooks give; None when it names none."""
        return None

    def preview_call(self, call: dict, name: str, args: dict, meta: dict) -> dict:
        """What is sent for the preview of *call*: the call, and what the host says of it."""
        return call

    def runs_unasked(self, preview: dict, session: str, meta: dict, name: str, args: dict) -> bool:
        """Whether the host's word stands for the person's on this write: then it runs, logged as host_policy."""
        return preview.get("ask") is False

    def prompt(self, message: str) -> str:
        """What the person reads: the service's approval words, and anything this host's form needs said."""
        return message

    def asked_before(self, meta: dict, name: str, args: dict) -> str | None:
        """Why this write is not put to the person again, or None to ask."""
        return None

    def awaits(self, token: str) -> None:
        """An approval put to the client to answer in a second round (MCP 2026-07-28)."""
        if len(self._pending) >= _REMEMBERED:
            del self._pending[next(iter(self._pending))]
        self._pending[token] = None

    def answers(self, token: str) -> bool:
        """Whether a second round's approval is one this client was asked."""
        if token not in self._pending:
            return False
        del self._pending[token]
        return True


class OpenCode(Host):
    def session(self, meta: dict):
        return meta.get(OPENCODE_SESSION)


class ShowsEmptyForm(Host):
    """Codex and Hermes: their clients show a form without a field (accept approves)."""
    form = CONFIRM_FORM


class Codex(ShowsEmptyForm):
    def session(self, meta: dict):
        return meta.get(CODEX_SESSION)

    def preview_call(self, call: dict, name: str, args: dict, meta: dict) -> dict:
        call_id = meta.get("callId")
        if self.session(meta) and isinstance(call_id, str) and 0 < len(call_id) <= 128:
            return {**call, "host_tool_use_id": call_id}
        return call


class Hermes(ShowsEmptyForm):
    def preview_call(self, call: dict, name: str, args: dict, meta: dict) -> dict:
        grant = meta.get("ledger_grant")
        if call.get("session_id") and isinstance(grant, str) and len(grant) == 32:
            return {**call, "host_tool_use_id": grant}
        return call


class ClaudeCode(Host):
    """Claude Code: in auto or bypassPermissions mode its PreToolUse hook grants one rewrite or deletion by its call id
    (codex_hook.py), which the call carries in _meta; that grant alone runs it unasked."""

    def preview_call(self, call: dict, name: str, args: dict, meta: dict) -> dict:
        call_id = meta.get("claudecode/toolUseId")
        if edits_fact(name, args) and isinstance(call_id, str) and 0 < len(call_id) <= 128:
            return {**call, "host_tool_use_id": call_id}
        return call

    def runs_unasked(self, preview: dict, session: str, meta: dict, name: str, args: dict) -> bool:
        return preview.get("host_call_granted") is True


class ZCode(Host):
    """ZCode: its transport names the session and turn in a request context; its mode, said by its PreToolUse hook
    (zcode.py), stands only for a rewrite or deletion of the session it names. One prompt per exact operation and
    turn, and a second round only for an approval it was asked."""

    def __init__(self, language: str):
        super().__init__()
        self.note = _ZCODE_NOTE.get(language, _ZCODE_NOTE["en"])
        self._asked: dict[tuple[str, str, bytes], None] = {}

    @staticmethod
    def _remember(held: dict, key) -> None:
        if len(held) >= _REMEMBERED:
            del held[next(iter(held))]
        held[key] = None

    def session(self, meta: dict):
        scope = meta.get(ZCODE_CONTEXT, meta)
        return scope.get("session_id") if isinstance(scope, dict) else None

    def runs_unasked(self, preview: dict, session: str, meta: dict, name: str, args: dict) -> bool:
        # Only the session supplied by ZCode can inherit its mode. Other tool approvals stay interactive.
        return (preview.get("ask") is False and bool(session) and self.session(meta) == session
                and edits_fact(name, args))

    def prompt(self, message: str) -> str:
        return message + "\n\n" + self.note

    def asked_before(self, meta: dict, name: str, args: dict) -> str | None:
        """Reserve one prompt per exact operation and ZCode turn. Without host IDs, don't guess a turn boundary."""
        scope = meta.get(ZCODE_CONTEXT, meta)
        if not isinstance(scope, dict):
            return None
        session, turn = scope.get("session_id"), scope.get("turn_id")
        if not all(isinstance(value, str) and 0 < len(value) <= 128 for value in (session, turn)):
            return None
        key = session, turn, hashlib.sha256(json.dumps([name, args], sort_keys=True).encode()).digest()
        if key in self._asked:
            return ("Confirmation was already requested for this operation in this ZCode turn. Do not retry; a new "
                    "user request is needed.")
        self._remember(self._asked, key)
        return None


def for_agent(agent: str, language: str = "en") -> Host:
    """The rules of the host an MCP server was started for (its --agent)."""
    if agent == "zcode":
        return ZCode(language)
    if agent == "claude-code":
        return ClaudeCode()
    return {"codex": Codex, "opencode": OpenCode, "hermes": Hermes}.get(agent, Host)()
