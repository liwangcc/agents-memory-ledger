"""Codex's UserPromptSubmit hook as a command (hooks.json "type": "command"). Codex writes the whole event to stdin,
agent_id included when the prompt is a subagent's task: Codex's own mark, which a hook of type mcp_tool cannot ask
for (a placeholder for a field the event lacks fails that hook). A subagent's task comes under its parent's session id
and was written by the parent's model: background, recalled for by nobody, and its turn is the service's to keep apart
from the parent's (its tools take none of the parent's corrections). Any other prompt is unverified: Codex does not
say whether a person, an automation or a script wrote it, and the service recalls for it unless its
recall.unverified_turns is "refuse". Messages between agents (InterAgentCommunication) never reach this hook.

Prints Codex's added context, or nothing; whatever fails, the prompt goes on without recalled memory. ZCode runs the
same command for its UserPromptSubmit, PreToolUse (the current mode) and PostToolUse (word of changed facts).

    python -m agents_memory_ledger.adapters.codex_hook --agent codex --data-dir DIR   (stdin: the hook event, JSON)"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from .. import client
from .. import config as settings
from .. import turn_recall
from . import edits_fact, zcode

_WAIT = 6.0  # seconds to reach or start the service, inside Codex's 8 for the hook
# what each host gives the recall hook (hosts/), less the second this process takes to start
_RECALL = {"codex": 7.0, "claude-code": 14.0, "zcode": 14.0}


def after_tool(event: dict, data_dir: Path, agent: str) -> dict:
    """PostToolUse (ZCode, Claude Code): what changed among the facts recalled for the session, in the same
    added-context shape. The service is told which files the tool wrote (client.wrote), for a fact's document among
    them. It runs after every tool, so it starts no service: with none running there is no recall to have changed."""
    service, session, cwd = client.find(data_dir), event.get("session_id"), event.get("cwd")
    if service is None or not isinstance(session, str) or not 0 < len(session) <= 128:
        return {}
    wrote = client.wrote(event.get("tool_name"), event.get("tool_input"), cwd if isinstance(cwd, str) else "")
    body = {"session_id": session, **({"wrote": wrote} if wrote else {})}
    status, found = client.call(service, "POST", "/v1/updates", body, agent=agent, timeout=5.0)
    notice = found.get("notice", "") if status == 200 else ""
    return {"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": notice}} if notice else {}


def answer(event: dict, data_dir: Path, agent: str) -> dict:
    """Codex's hook output for *event*: {} for nothing to add."""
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
    prompt, session, turn = event.get("prompt"), event.get("session_id"), event.get("turn_id")
    if not isinstance(prompt, str) or not isinstance(session, str) or not 0 < len(session) <= 128:
        return {}
    body = {"prompt": prompt, "session_id": session, "source": "background" if event.get("agent_id") else "unverified"}
    if isinstance(turn, str) and 0 < len(turn) <= 128:
        body["turn_id"] = turn
    found = turn_recall.ask(data_dir, body, agent, _RECALL.get(agent, 7.0))
    if not found.get("context"):
        return {}
    out = {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": found["context"]}}
    # A line for the person that facts were recalled, and which: the hosts show systemMessage and give the model none
    # of it (Codex: a warning under the hook's run; Claude Code: a hook message; ZCode ignores a field it does not know)
    return {**out, "systemMessage": found["indicator"]} if found.get("indicator") else out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--agent", default="codex")
    parser.add_argument("--data-dir", type=Path)
    options = parser.parse_args()
    try:
        event = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        out = answer(event if isinstance(event, dict) else {},
                     Path(options.data_dir or settings.default_data_dir()).expanduser().resolve(), options.agent)
    except Exception as exc:  # noqa: BLE001 - a failing hook must not hold up the person's prompt
        print(f"agents-memory-ledger: no recall for this prompt ({type(exc).__name__})", file=sys.stderr)
        return
    if out:  # ASCII JSON: Codex reads the output as UTF-8, whatever this console's code page is
        sys.stdout.write(json.dumps(out))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
