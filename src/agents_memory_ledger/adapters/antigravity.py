"""Antigravity's PreInvocation and PostToolUse hooks as a command (hooks.json). Antigravity writes the event to stdin
(conversationId, hookEventName, ...). PreInvocation runs before each model call of a turn. The first (invocationNum 0)
recalls for lastUserInput and puts the memory before the model as an injected system message; a later one, after a
tool, puts word of the recalled facts that changed since, and the facts that bear on what the tools did. Antigravity
does not say who wrote lastUserInput: the turn is unverified, recalled for unless the service's recall.unverified_turns
is "refuse".

PostToolUse runs after a tool that changes something or runs a command (TOOLS), and has no way to put a word before the
model. So it tells the service what the tool was given and is gone; the service looks that up meanwhile, and the next
PreInvocation takes what was found. A service of before that is told nothing: what it found would be lost. https://antigravity.google/docs/hooks/, read 2027-01-02.

Neither hook is given what the agent said last, which a message like "the second one then" answers. Where the user has
set recall.antigravity_reply, and only then, the first call of a turn looks it up at the end of the conversation's own
record, the file that the event names (transcriptPath): that one text goes with the recall, as the other hosts' hooks
hand it in, and nothing else of the record is used or kept (_said_before).

Antigravity also opens a turn when a background task ends, with the last user message unchanged. The message's
digest is the turn id, and the service recalls for one turn id once (again, it is input steered into that turn).
shortcut: the same message sent twice in a row is recalled for once; read the transcript to tell them apart.

Antigravity's parser refuses a result with any field it does not know (metadata included) and drops the whole
injection, so the result is the system message alone: the line naming the recalled facts for the person is not shown.
Whatever fails, the turn goes on without recalled memory.

    python -m agents_memory_ledger.adapters.antigravity --agent antigravity --data-dir DIR   (stdin: the event, JSON)"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path

from .. import client, turn_recall, user_input
from . import hook_options

_RECALL = 9.0  # seconds, of the 10 the hook is given (install.antigravity_entries): this process takes one to start
_UPDATES = 7.0  # seconds: 5 as the other hosts' hooks give it, and 2 for a tool still being looked up (core._ACT_WAIT)
# The tools heard of, as the matcher in hooks.json has them, and what client.doing and client.wrote are told they are. The
# last three are names Antigravity has retired: it matches a tool by the name it has in that version
TOOLS = {"run_command": "run_command", "write_file": "write_file", "edit_file": "edit_file",
         "write_to_file": "write_file", "replace_file_content": "edit_file", "multi_replace_file_content": "edit_file"}
# What they are given (CommandLine; Path, Content; Path, Target, Replacement; the rest of them the retired ones'), by the
# names those two know: the file first, what is new, and what an edit takes out last. Any other name is passed over
_GIVEN = (("command", ("commandline", "command", "cmd")), ("path", ("path", "targetfile")),
          ("new", ("content", "replacement", "codecontent", "replacementcontent", "replacementchunks")),
          ("old", ("target", "targetcontent")))


# The directories of its app, its command line and its IDE beside its configuration, and a conversation's record in them
_APPS, _RECORD = ("antigravity", "antigravity-cli", "antigravity-ide"), (".system_generated", "logs", "transcript.jsonl")
# What is read of a record, from its end, and how much at a time, in bytes; and the longest reply that is handed in, in
# characters, as of the other hosts (codex_hook.py), and with the message: six bytes each at most, the service refuses a megabyte
_FAR, _BLOCK, _MOST_REPLY, _MOST = 1 << 20, 1 << 16, 20_000, 150_000


def injected(text: str) -> dict:
    """Antigravity's PreInvocationHookResult that puts *text* before the model, and nothing else."""
    return {"injectSteps": [{"systemMessage": {"systemMessage": text}}]}


def _given(args):
    if isinstance(args, list):  # replacementchunks
        return [_given(one) for one in args[:200]]
    if not isinstance(args, dict):
        return args
    held = {str(name).replace("_", "").lower(): value for name, value in args.items()}
    return {name: _given(held[theirs]) for name, names in _GIVEN for theirs in names if held.get(theirs)}


def after_tool(event: dict, session: str, data_dir: Path, agent: str) -> None:
    """Tell the service what a tool did, and do not wait for what comes of it. Nothing of a tool that failed, and no lookup
    for a subagent's, as with the other hosts. It starts no service: with none running nothing was recalled."""
    ran = event.get("toolCall")
    name, args = (ran.get("name"), _given(ran.get("args"))) if isinstance(ran, dict) else (None, None)
    tool = TOOLS.get(name) if isinstance(name, str) else None
    if tool is None or not isinstance(args, dict) or event.get("error"):
        return
    cwd, aside = event.get("cwd"), event.get("rootConversationId") not in (None, "", session)
    wrote = client.wrote(tool, args, cwd if isinstance(cwd, str) else "")
    doing = "" if aside else client.doing(tool, args)
    service = client.find(data_dir) if wrote or doing else None
    if service is None or not service.get("later"):
        return
    told = {**({"wrote": wrote} if wrote else {}), **({"doing": doing} if doing and service.get("acts") else {})}
    if told:
        client.call(service, "POST", "/v1/updates", {"session_id": session, "later": True, **told}, agent=agent, timeout=2.0)


def _record(event: dict, session: str, data_dir: Path) -> Path | None:
    """The record of this conversation, where the event names it and it is where Antigravity keeps its own. What else the
    event may name is not opened, nor looked at."""
    given = event.get("transcriptPath")
    if not isinstance(given, str) or not given or not re.fullmatch(r"[A-Za-z0-9_-]+", session):  # a name, and no path
        return None
    from .hosts.common import installed  # the directory it was installed into, as said.py has it

    def same(path: Path) -> bool:
        return os.path.normcase(os.path.normpath(given)) == os.path.normcase(path)
    home = Path(installed(data_dir).get("antigravity") or Path.home() / ".gemini" / "config").expanduser().parent
    for app in _APPS:
        brain, record = home / app / "brain", Path(session, *_RECORD)
        real = brain.resolve() / record  # the user may keep that directory elsewhere, by a link; below it nothing is one
        if same(brain / record) or same(real):
            return real if real.resolve() == real and real.is_file() else None  # no link, and no pipe that would hold the hook up
    return None


def _backwards(path: Path) -> Iterator[dict]:
    """The messages and the model's answers in a record, the last first, as far back as _FAR."""
    with path.open("rb") as file:
        at = file.seek(0, os.SEEK_END)
        stop, rest = max(0, at - _FAR), b""
        while at > stop:
            size = min(_BLOCK, at - stop)
            at = file.seek(at - size)
            rest, *lines = (file.read(size) + rest).split(b"\n")
            if at == 0:
                rest, lines = b"", [rest, *lines]
            for line in reversed(lines):
                if b"USER_INPUT" in line or b"PLANNER_RESPONSE" in line:  # what tools put out is passed over unread
                    try:
                        step = json.loads(line)
                    except (ValueError, RecursionError):
                        continue  # the line being written now
                    if isinstance(step, dict):
                        yield step


def _said_before(path: Path, asked: str) -> str:
    """What the agent said last to the person before the message *asked*, by the record of the conversation: the answer that
    ended the turn before. "" where there is none: a turn that was broken off has none, and an older turn's is not it.
    The message itself may be in the record already, or not yet."""
    passed = False
    for step in _backwards(path):
        content, kind = step.get("content"), (step.get("source"), step.get("type"))
        content = content if isinstance(content, str) else ""
        if step.get("type") == "USER_INPUT":
            cut = "content" in (step.get("truncated_fields") or ())
            if passed or not (" ".join(asked[:200].split()) in " ".join(content.split()) if cut else
                              user_input.clean(content).split() == asked.split()):
                return ""
            passed = True
        elif kind == ("MODEL", "PLANNER_RESPONSE") and step.get("status") == "DONE" and content.strip() and not step.get("tool_calls"):
            return content if len(content) <= _MOST_REPLY else ""
    return ""


def _answers(event: dict, session: str, asked: str, data_dir: Path) -> dict:
    """What the recall says of the reply that the message *asked* answers: the reply, or that this host left it out."""
    reply = ""
    if event.get("rootConversationId") in (None, "", session):  # a subagent's task answers nothing of its own
        try:
            path = _record(event, session, data_dir)
            reply = _said_before(path, asked) if path else ""
        except Exception:  # noqa: BLE001 - no such record, or one that cannot be read: the recall goes on without
            pass
    return {"before": reply} if reply and len(event["lastUserInput"]) + len(reply) <= _MOST else {"unheard": True}


def answer(event: dict, data_dir: Path, agent: str) -> dict:
    """The hook's result for *event*: {} for nothing to put before the model."""
    session, later = event.get("conversationId"), event.get("invocationNum")
    if not isinstance(session, str) or not 0 < len(session) <= 128:
        return {}
    if event.get("hookEventName") == "PostToolUse" or "toolCall" in event or "stepIdx" in event:
        after_tool(event, session, data_dir, agent)
        return {}  # all it takes here is overwriteResult, which would put our words in the place of the tool's
    if isinstance(later, int) and later > 0:  # after a tool: no service running means nothing was recalled
        service = client.find(data_dir)
        if service is None:
            return {}
        status, found = client.call(service, "POST", "/v1/updates", {"session_id": session, "within": _UPDATES}, agent=agent,
                                    timeout=_UPDATES)
        notice = found.get("notice", "") if status == 200 else ""
        return injected(notice) if notice else {}
    prompt = event.get("lastUserInput")
    words = user_input.clean(prompt) if isinstance(prompt, str) else ""
    if not words:
        return {}
    # Metadata can change on a background wake. Hash all the user's words before clipping,
    # while leaving the complete input available for the service's credential check.
    turn = "message-" + hashlib.sha256(words.encode("utf-8")).hexdigest()[:32]
    body = {"prompt": prompt, "session_id": session, "source": "unverified", "turn_id": turn}
    found = turn_recall.ask(data_dir, body, agent, _RECALL, lambda service: (
        _answers(event, session, words, data_dir) if service.get("transcript") else {"unheard": True}))
    return injected(found["context"]) if found.get("context") else {}


def main() -> None:
    out: dict = {}
    try:
        agent, data_dir = hook_options("antigravity")
        event = json.loads(sys.stdin.buffer.read().decode("utf-8") or "{}")
        out = answer(event if isinstance(event, dict) else {}, data_dir, agent)
    except Exception as exc:  # noqa: BLE001 - a failing hook must not hold up the turn
        print(f"agents-memory-ledger: no recall for this turn ({type(exc).__name__})", file=sys.stderr)
    sys.stdout.write(json.dumps(out))  # always a result, {} for none, as Antigravity reads one
    sys.stdout.flush()


if __name__ == "__main__":
    main()
