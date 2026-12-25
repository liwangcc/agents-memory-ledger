"""`agents-memory-ledger approve`: a rewrite or deletion that an agent asked for and could not put to the person, answered by
them in a terminal. For a client that shows no question on a system where this program has no dialog of its own (Linux,
macOS): it needs no desktop. The service keeps the request (service.py, _leave) until approvals.token_seconds are over."""
from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path

from . import client
from . import config as settings

_WORDS = {"en": ("{} of {}, from {}. {} minutes left.", "Do it? [y/N] ", "Nothing is waiting for an answer."),
          "zh": ("第 {} 条，共 {} 条，来自 {}，还剩 {} 分钟。", "执行吗？[y/N] ", "没有在等你确认的修改。")}


def command(data_dir: Path) -> str:
    """What the person types, in a shell that may know neither our directory nor the agent's environment."""
    linked, beside = Path.home() / ".local/bin/agents-memory-ledger", Path(sys.executable).with_name("agents-memory-ledger")
    program = "~/.local/bin/agents-memory-ledger" if linked.exists() else shlex.quote(str(beside)) if beside.exists() else "agents-memory-ledger"
    here = not os.environ.get(settings.ENV_DIR) and Path(data_dir).resolve() == settings.default_data_dir().resolve()
    return f"{program} approve" + ("" if here else f" --data-dir {shlex.quote(str(data_dir))}")


def _plain(text: str) -> str:
    """*text* as a terminal may show it: a fact's own text could hold codes that move the cursor or hide a line."""
    return "".join(c for c in text if c == "\n" or c.isprintable())


def ask(data_dir: Path) -> dict:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):  # against a slip, not an attack: a program can make itself a terminal
        raise PermissionError("Only a person can answer, in a terminal of their own: an agent must not.")
    service = client.find(data_dir)
    if service is None:
        return {"waiting": 0}
    intro, question, none = _WORDS[settings.load(data_dir).values["approvals"]["language"]]
    waiting = client.call(service, "GET", "/v1/approvals/left")[1].get("waiting", [])
    done = []
    for number, one in enumerate(waiting, 1):
        print(intro.format(number, len(waiting), _plain(one["agent"]), one["seconds"] // 60 + 1), _plain(one["message"]), sep="\n\n")
        try:
            yes = input(question).strip().lower() in ("y", "yes", "是")
        except EOFError:
            break
        status, answer = client.call(service, "POST", "/v1/approvals/decide", {"id": one["id"], "approve": yes})
        done.append({"approved": yes, **({} if status == 200 and "error" not in answer.get("result", {}) else
                                         {"error": answer.get("message") or answer["result"]["error"]})})
        print()
    if not waiting:
        print(none)
    return {"waiting": len(waiting) - len(done), "answered": done}
