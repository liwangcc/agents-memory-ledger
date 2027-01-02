"""Codex's UserPromptSubmit hook as a command (hooks.json "type": "command"). Codex writes the whole event to stdin,
agent_id included when the prompt is a subagent's task: Codex's own mark, which a hook of type mcp_tool cannot ask
for (a placeholder for a field the event lacks fails that hook). A subagent's task comes under its parent's session id
and was written by the parent's model: background, recalled for by nobody, and its turn is the service's to keep apart
from the parent's (its tools take none of the parent's corrections). Any other prompt is unverified: Codex does not
say whether a person, an automation or a script wrote it, and the service recalls for it unless its
recall.unverified_turns is "refuse". Messages between agents (InterAgentCommunication) never reach this hook.

Prints Codex's added context, or nothing; whatever fails, the prompt goes on without recalled memory. ZCode runs the
same command for its UserPromptSubmit, PreToolUse (the current mode) and PostToolUse (word of changed facts). They and
Claude Code run it for Stop, the end of a turn: the agent's last reply goes to the service, which looks the next message
up with it; and for SessionStart where a compaction is what starts it: what memory had given the session's last turns
comes again.

    python -m agents_memory_ledger.adapters.codex_hook --agent codex --data-dir DIR   (stdin: the hook event, JSON)"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

from .. import client, turn_recall
from . import edits_fact, hook_options, zcode

_WAIT = 6.0  # seconds to reach or start the service, inside Codex's 8 for the hook
# what each host gives the recall hook (hosts/), less the second this process takes to start
_RECALL = {"codex": 7.0, "claude-code": 14.0, "zcode": 14.0}
# The service takes a message of so many characters, in a request of a megabyte (some characters are twelve bytes on the
# way). Of a longer one its two ends; of a longer reply nothing, for the service is to screen it whole.
_MOST_PROMPT, _MOST_BYTES, _MOST_REPLY = 1 << 19, 1_000_000, 20_000
_AT_A_CUT = 200  # characters


def after_tool(event: dict, data_dir: Path, agent: str) -> dict:
    """PostToolUse (ZCode, Claude Code): what changed among the facts recalled for the session, in the same
    added-context shape. The service is told which files the tool wrote (client.wrote), for a fact's document among
    them. It runs after every tool, so it starts no service: with none running there is no recall to have changed."""
    service, session, cwd = client.find(data_dir), event.get("session_id"), event.get("cwd")
    if service is None or not isinstance(session, str) or not 0 < len(session) <= 128:
        return {}
    wrote = client.wrote(event.get("tool_name"), event.get("tool_input"), cwd if isinstance(cwd, str) else "")
    # not what a subagent does: its parent would not see what that brings, nor be given it again
    aside = _subagent(event, agent)
    doing = client.doing(event.get("tool_name"), event.get("tool_input")) if service.get("acts") and not aside else ""
    body = {"session_id": session, **({"wrote": wrote} if wrote else {}), **({"doing": doing} if doing else {}), **({"subagent": True} if aside else {}), "within": client.TOOL_WAIT}
    status, found = client.call(service, "POST", "/v1/updates", body, agent=agent, timeout=client.TOOL_WAIT)
    notice = found.get("notice", "") if status == 200 else ""
    return {"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": notice}} if notice else {}


def _subagent(event: dict, agent: str) -> bool:
    """Whether a tool ran, or a turn ended, in a subagent, under its parent's session. Claude Code gives agent_id there, and agent_type in a main
    thread that was started as an agent too; ZCode gives agent_type alone, "main" in the main thread."""
    return bool(event.get("agent_id")) or agent == "zcode" and event.get("agent_type") not in (None, "", "main")


def after_turn(event: dict, data_dir: Path, agent: str) -> dict:
    """Stop (Codex, ZCode, Claude Code): what the agent said last goes to the service, for the session's next message to be looked up
    with. Whole or not at all, as the service screens it for credentials. It runs at the end of every turn and starts no
    service. Nothing to add to the turn either way."""
    service, session, reply = client.find(data_dir), event.get("session_id"), event.get("last_assistant_message")
    if service is None or _subagent(event, agent) or not isinstance(session, str) or not 0 < len(session) <= 128:
        return {}  # what a subagent says is not what its parent's session said last
    whole = reply if isinstance(reply, str) and len(reply) <= _MOST_REPLY else ""  # empty: the older one goes all the same
    client.call(service, "POST", "/v1/replied", {"session_id": session, "reply": whole, **_turn(event)}, agent=agent, timeout=2.0)
    return {}


def after_compaction(event: dict, data_dir: Path, agent: str) -> dict:
    """SessionStart with the source "compact" (Codex, ZCode, Claude Code): the host has put a summary in the place of what the session had
    read, with what memory had given it. What its last turns were given goes into the new context. A service that stopped
    meanwhile is started: what a session was given is kept over that, and it would hold it back for turns to come."""
    session = event.get("session_id")
    if event.get("source") != "compact" or _subagent(event, agent) or not isinstance(session, str) or not 0 < len(session) <= 128:
        return {}
    ends = time.monotonic() + 6.5  # inside Codex's 8 for the hook, with the start of this process
    service = client.ensure(data_dir, wait=3.0)
    status, found = client.call(service, "POST", "/v1/compacted", {"session_id": session}, agent=agent,
                                timeout=max(.5, min(4.0, ends - time.monotonic())))
    context = found.get("context", "") if status == 200 else ""
    return {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": context}} if context else {}


def _turn(event: dict) -> dict:
    turn = event.get("turn_id")
    return {"turn_id": turn} if isinstance(turn, str) and 0 < len(turn) <= 128 else {}


def _sendable(prompt: str) -> str:
    """*prompt* as the service takes it: of one too long the two ends, of which it reads less than that. First without
    what its host put around it, which the service could not tell once a tag is cut off; and without the rest of the line
    at the cut, which may be half a credential that nothing marks as one any more."""
    def fits(text):
        return len(text) <= _MOST_PROMPT and (len(text) * 12 < _MOST_BYTES or len(json.dumps(text)) <= _MOST_BYTES)

    if fits(prompt):
        return prompt
    from .. import user_input
    text = whole = user_input.clean(prompt)
    keep = _MOST_PROMPT // 2
    while not fits(text):
        head, tail = whole[:keep], whole[-keep:]
        line = tail.find("\n", 0, _AT_A_CUT) + 1
        text = head[:max(head.rfind("\n"), len(head) - _AT_A_CUT)] + "\n" + tail[line or _AT_A_CUT:]
        keep //= 2
    return text


def answer(event: dict, data_dir: Path, agent: str) -> dict:
    """Codex's hook output for *event*: {} for nothing to add."""
    if event.get("hook_event_name") == "Stop":
        return after_turn(event, data_dir, agent)
    if event.get("hook_event_name") == "SessionStart":
        return after_compaction(event, data_dir, agent)
    if event.get("hook_event_name") == "PreToolUse" and agent == "zcode":
        return zcode.before_tool(event, data_dir)
    if event.get("hook_event_name") == "PreToolUse" and agent in ("codex", "claude-code"):
        call_id, args = event.get("tool_use_id"), event.get("tool_input")
        name = str(event.get("tool_name", "")).removeprefix("mcp__agents_memory_ledger__")
        session = event.get("session_id")
        mode = event.get("permission_mode")
        if not (isinstance(args, dict) and event.get("tool_name") == f"mcp__agents_memory_ledger__{name}"
                and isinstance(call_id, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", call_id)):
            return {}
        if agent == "codex":
            if (mode != "bypassPermissions" or name not in ("fact_store", "fact_feedback", "fact_experience")
                    or not isinstance(session, str) or not 0 < len(session) <= 128):
                return {}
            body = {"tool": name, "args": args, "session_id": session}
        elif mode in ("auto", "bypassPermissions") and edits_fact(name, args):
            body = {"tool": name, "args": args}
        else:
            return {}
        client.call(client.ensure(data_dir, wait=_WAIT), "POST", f"/v1/approvals/grant/{call_id}",
                    body, agent=agent, instance=f"{agent}-pre-tool", timeout=5)
        return {}
    if event.get("hook_event_name") == "PostToolUse":
        return after_tool(event, data_dir, agent)
    prompt, session = event.get("prompt"), event.get("session_id")
    if not isinstance(prompt, str) or not isinstance(session, str) or not 0 < len(session) <= 128:
        return {}
    body = {"prompt": _sendable(prompt), "session_id": session, "source": "background" if event.get("agent_id") else "unverified", **_turn(event)}
    found = turn_recall.ask(data_dir, body, agent, _RECALL.get(agent, 7.0))
    if not found.get("context"):
        return {}
    out = {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": found["context"]}}
    # A line for the person that facts were recalled, and which: the hosts show systemMessage and give the model none
    # of it (Codex: a warning under the hook's run; Claude Code: a hook message; ZCode ignores a field it does not know)
    return {**out, "systemMessage": found["indicator"]} if found.get("indicator") else out


def main() -> None:
    event = {}
    try:
        agent, data_dir = hook_options("codex")
        read = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        event = read if isinstance(read, dict) else {}
        out = answer(event, data_dir, agent)
    except Exception as exc:  # noqa: BLE001 - a failing hook must not hold up the person's prompt
        out = {}
        what = {"Stop": "the reply was not passed on", "SessionStart": "nothing is given again after the compaction"}.get(
            event.get("hook_event_name"), "no recall for this prompt")
        print(f"agents-memory-ledger: {what} ({type(exc).__name__})", file=sys.stderr)
    if out or event.get("hook_event_name") == "Stop":  # a Stop hook has to answer in JSON, even with nothing to say
        # ASCII JSON: Codex reads the output as UTF-8, whatever this console's code page is
        sys.stdout.write(json.dumps(out))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
