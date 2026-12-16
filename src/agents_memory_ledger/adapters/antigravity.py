"""Antigravity's PreInvocation hook as a command (hooks.json), run before each model call of a turn. Antigravity writes
the event to stdin (conversationId, lastUserInput, invocationNum, ...). The first call of a turn (invocationNum 0)
recalls for lastUserInput and puts the memory before the model as an injected system message; a later one, after a
tool, puts word of the recalled facts that changed since. Antigravity does not say who wrote lastUserInput: the turn
is unverified, recalled for unless the service's recall.unverified_turns is "refuse".

Antigravity also opens a turn when a background task ends, with the last user message unchanged. The message's
digest is the turn id, and the service recalls for one turn id once (again, it is input steered into that turn).
shortcut: the same message sent twice in a row is recalled for once; read the transcript to tell them apart.

Antigravity's parser refuses a result with any field it does not know (metadata included) and drops the whole
injection, so the result is the system message alone: the line naming the recalled facts for the person is not shown.
Whatever fails, the turn goes on without recalled memory.

    python -m agents_memory_ledger.adapters.antigravity --agent antigravity --data-dir DIR   (stdin: the event, JSON)"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from .. import client
from .. import config as settings
from .. import user_input

_WAIT = 6.0  # seconds to reach or start the service, inside the 10 the hook is given (install.antigravity_entries)


def injected(text: str) -> dict:
    """Antigravity's PreInvocationHookResult that puts *text* before the model, and nothing else."""
    return {"injectSteps": [{"systemMessage": {"systemMessage": text}}]}


def answer(event: dict, data_dir: Path, agent: str) -> dict:
    """The hook's result for *event*: {} for nothing to put before the model."""
    session, later = event.get("conversationId"), event.get("invocationNum")
    if not isinstance(session, str) or not 0 < len(session) <= 128:
        return {}
    if isinstance(later, int) and later > 0:  # after a tool: no service running means nothing was recalled
        service = client.find(data_dir)
        if service is None:
            return {}
        status, found = client.call(service, "POST", "/v1/updates", {"session_id": session}, agent=agent, timeout=5.0)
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
    status, found = client.call(client.ensure(data_dir, wait=_WAIT), "POST", "/v1/recall", body, agent=agent,
                                timeout=7.0)
    return injected(found["context"]) if status == 200 and found.get("context") else {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--agent", default="antigravity")
    parser.add_argument("--data-dir", type=Path)
    options = parser.parse_args()
    out: dict = {}
    try:
        event = json.loads(sys.stdin.buffer.read().decode("utf-8") or "{}")
        out = answer(event if isinstance(event, dict) else {},
                     Path(options.data_dir or settings.default_data_dir()).expanduser().resolve(), options.agent)
    except Exception as exc:  # noqa: BLE001 - a failing hook must not hold up the turn
        print(f"agents-memory-ledger: no recall for this turn ({type(exc).__name__})", file=sys.stderr)
    sys.stdout.write(json.dumps(out))  # always a result, {} for none, as Antigravity reads one
    sys.stdout.flush()


if __name__ == "__main__":
    main()
