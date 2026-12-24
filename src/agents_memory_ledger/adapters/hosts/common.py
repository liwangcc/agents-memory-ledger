"""What every host's registration shares: the server's name, a file replaced with a backup of what it held
before, and where an adapter was installed from a data directory."""
from __future__ import annotations

import json
import logging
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
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read(path: Path) -> str:
    """The text of *path*, "" of none. A ValueError names the file: of the several a host has, the one to correct."""
    try:
        return path.read_text(encoding="utf-8") if path.is_file() else ""
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: not UTF-8 ({exc})") from None


def parsed(path: Path, loads, kind: str) -> dict:
    """What *path* holds, as *loads* reads it; a ValueError as read's."""
    text = read(path)
    try:
        return loads(text or ("{}" if kind == "JSON" else ""))
    except ValueError as exc:
        raise ValueError(f"{path}: not valid {kind} ({exc})") from None


def why(exc: Exception) -> str:
    """What to tell the user of settings that could not be read. A file of another shape shows as an error of this
    program's own, which it may be as well: then its kind and place are told, and logged."""
    if not isinstance(exc, (AttributeError, TypeError)):
        return str(exc)
    from ... import lifecycle

    logging.getLogger("agents_memory_ledger.service").warning("settings could not be read (%s)", lifecycle.failed(exc))
    return f"a file of its settings has another shape than expected, or this program is at fault ({lifecycle.failed(exc, 2)})"


def installed(data_dir: Path, strict: bool = False) -> dict:
    """The agents an adapter was installed for from this data directory, with the directory it went into: what
    the doctor holds a missing registration against (another tool rewriting an agent's settings loses it). *strict*: a
    ValueError for a file that is no such list, which is taken for an empty one otherwise."""
    path = Path(data_dir) / "agents.json"
    try:
        known = parsed(path, json.loads, "JSON")
        if strict and not (isinstance(known, dict) and all(isinstance(home, str) for home in known.values())):
            raise ValueError(f"{path}: not a list of agents, each with its directory")
    except ValueError:
        if strict:
            raise
        return {}
    return {agent: home for agent, home in known.items() if isinstance(home, str)} if isinstance(known, dict) else {}


def remember(data_dir: Path, agent: str, home: Path | None) -> None:
    known, path = installed(data_dir), Path(data_dir) / "agents.json"
    try:
        installed(data_dir, strict=True)
    except ValueError:  # what else it held may be read there
        shutil.copy2(path, path.with_name("agents.json.unreadable"))
    if home is None:
        known.pop(agent, None)
    else:
        known[agent] = str(home)
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(known, indent=2) + "\n", encoding="utf-8")


def hook_events(path: Path, settings, where: str, events: tuple) -> dict:
    """The groups of hooks by event at *where* ("hooks.events") in a host's *settings*, made there when missing. A
    ValueError names the file where they have another shape: nothing is written into what the host may read otherwise."""
    at = settings
    for name in where.split("."):
        if isinstance(at, dict) and at.get(name) is None:
            at[name] = {}
        at = at.get(name) if isinstance(at, dict) else None
    for event in events if isinstance(at, dict) else ():
        if at.get(event, []) is None:
            del at[event]
    if not isinstance(at, dict) or not all(isinstance(at.get(event, []), list) for event in events):
        raise ValueError(f"{path}: {where} is not laid out as its host reads it, so nothing was changed. Correct it by hand")
    return at


def hooks_of(group) -> list:
    """The hooks of one group; none of one that has another shape."""
    hooks = group.get("hooks") if isinstance(group, dict) else None
    return [hook for hook in hooks if isinstance(hook, dict)] if isinstance(hooks, list) else []
