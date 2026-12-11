"""What every host's registration shares: the server's name, a file replaced with a backup of what it held
before, and where an adapter was installed from a data directory."""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path


SERVER = "agents_memory_ledger"
PLUGIN = "agents-memory-ledger"
CODEX_HOOK = "agents_memory_ledger.adapters.codex_hook"  # the before-turn hook as a command, which reads the whole event
UNQUOTED = re.compile(r'[\s"&<>()@^|%!]')  # what cmd.exe /C would need quotes for, which it cannot take inside
PACKAGE = Path(__file__).resolve().parent.parent.parent  # agents_memory_ledger


def write(path: Path, text: str) -> None:
    """Replace *path*, keeping what it held before the first change as <name>.agents-memory-ledger.bak."""
    path.parent.mkdir(parents=True, exist_ok=True)
    backup = path.with_name(path.name + ".agents-memory-ledger.bak")
    if path.is_file() and not backup.exists():
        shutil.copy2(path, backup)
    temporary = path.with_name(path.name + ".agents-memory-ledger.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def installed(data_dir: Path) -> dict:
    """The agents an adapter was installed for from this data directory, with the directory it went into: what
    the doctor holds a missing registration against (another tool rewriting an agent's settings loses it)."""
    try:
        return json.loads(read(Path(data_dir) / "agents.json") or "{}")
    except ValueError:
        return {}


def remember(data_dir: Path, agent: str, home: Path | None) -> None:
    known = installed(data_dir)
    if home is None:
        known.pop(agent, None)
    else:
        known[agent] = str(home)
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    (Path(data_dir) / "agents.json").write_text(json.dumps(known, indent=2) + "\n", encoding="utf-8")
