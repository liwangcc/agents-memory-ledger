"""Antigravity: this package's MCP server in its mcp_config.json, and in its hooks.json the hook before each model call
and the one after the tools that change something or run a command (both are adapters/antigravity.py)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from ...config import ENV_DIR, default_data_dir
from ..antigravity import TOOLS
from .common import PLUGIN, SERVER, UNQUOTED, read, remember, write


ANTIGRAVITY_HOOK = f"{PLUGIN}-recall"  # our entry in Antigravity's hooks.json


def antigravity_home(given: Path | None = None) -> Path:
    """Antigravity's global configuration directory, where its mcp_config.json and hooks.json are."""
    return Path(given or Path.home() / ".gemini" / "config").expanduser()


def antigravity_entries(data_dir: Path) -> tuple[dict, dict]:
    """Our server in mcp_config.json and our entry in hooks.json. Antigravity runs the hook's command line as written:
    a path with a space or a shell character is refused rather than quoted for a shell not known here. The default data
    directory, which has a space on macOS, needs no naming: the hook finds it itself."""
    named = f" --data-dir {data_dir}"
    if (UNQUOTED.search(str(data_dir)) and not os.environ.get(ENV_DIR)  # which Antigravity may not be started with
            and Path(data_dir).resolve() == default_data_dir().resolve()):
        named = ""
    if UNQUOTED.search(f"{sys.executable}{named.removeprefix(' --data-dir ')}"):
        raise ValueError(f"{sys.executable} or {data_dir} holds a space or a shell character, which Antigravity's "
                         "command hook cannot be given as written: install to paths without them")
    server = {"command": sys.executable,
              "args": ["-m", "agents_memory_ledger.adapters.mcp", "--agent", "antigravity", "--data-dir", str(data_dir)]}
    command = f"{sys.executable} -m agents_memory_ledger.adapters.antigravity --agent antigravity{named}"
    after = {"matcher": f"^({'|'.join(TOOLS)})$", "hooks": [{"type": "command", "command": command, "timeout": 5}]}
    return server, {"PreInvocation": [{"type": "command", "command": command, "timeout": 10}], "PostToolUse": [after]}


def _antigravity_files(home: Path) -> tuple[dict, dict]:
    return json.loads(read(home / "mcp_config.json") or "{}"), json.loads(read(home / "hooks.json") or "{}")


def antigravity_status(data_dir: Path, home: Path) -> dict:
    """Our server and hooks in Antigravity's files: installed, differs, missing, or outdated: as an older version left
    them, before there was a hook after a tool, which go on working (read only)."""
    (server, hook), (config, hooks) = antigravity_entries(data_dir), _antigravity_files(home)

    def state(held, ours) -> str:
        return "missing" if held is None else "installed" if held == ours else "differs"
    held = hooks.get(ANTIGRAVITY_HOOK)
    return {"home": str(home), "mcp_server": state(config.get("mcpServers", {}).get(SERVER), server),
            "hook": "outdated" if held == {"PreInvocation": hook["PreInvocation"]} else state(held, hook)}


def install_antigravity(data_dir: Path, home: Path) -> dict:
    (server, hook), (config, hooks) = antigravity_entries(data_dir), _antigravity_files(home)
    config.setdefault("mcpServers", {})[SERVER] = server
    hooks[ANTIGRAVITY_HOOK] = hook
    write(home / "mcp_config.json", json.dumps(config, indent=2) + "\n")
    write(home / "hooks.json", json.dumps(hooks, indent=2) + "\n")
    remember(data_dir, "antigravity", home)
    return {**antigravity_status(data_dir, home),
            "next": "Restart Antigravity once; a later version of this program needs no restart.",
            "approvals": "Antigravity asks by no form and does not say its permission mode: a rewrite or deletion is "
                         + ("asked about in this program's own dialog" if os.name == "nt" else
                            "left for you to answer with `agents-memory-ledger approve` in a terminal")
                         + ", unless approvals.unasked_agents in memory.toml lists antigravity."}


def remove_antigravity(data_dir: Path, home: Path) -> dict:
    config, hooks = _antigravity_files(home)
    if config.get("mcpServers", {}).pop(SERVER, None) is not None:
        write(home / "mcp_config.json", json.dumps(config, indent=2) + "\n")
    if hooks.pop(ANTIGRAVITY_HOOK, None) is not None:
        write(home / "hooks.json", json.dumps(hooks, indent=2) + "\n")
    remember(data_dir, "antigravity", None)
    return {"home": str(home), "mcp_server": "missing", "hook": "missing", "next": "Restart Antigravity."}
