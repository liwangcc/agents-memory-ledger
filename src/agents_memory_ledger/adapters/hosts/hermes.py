"""Hermes: the provider plugin (a directory in the profile) and, when Hermes gets the memory tools from this
package's MCP server, the lines for its config.yaml, which is never written here."""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path

from .common import PACKAGE, PLUGIN, SERVER, read, remember


_PROVIDER = re.compile(r"(?m)^memory:[ \t]*\n(?:[ \t]+.*\n)*?[ \t]+provider:[ \t]*([^\s#]+)")
_PLUGIN_SOURCE = Path(__file__).resolve().parent.parent / "hermes_plugin"
_CLIENT = ("__init__.py", "client.py", "lifecycle.py", "config.py", "host.py")  # what client.py imports, no more
# Where Hermes gets the memory tools. "mcp": from this package's MCP server, which asks the person itself through
# Hermes' question prompt. "plugin": from the provider plugin, whose approvals need a Hermes that
# hands the approved arguments back to the tool (approved_args: not in upstream Hermes).
HERMES_TOOLS = ("mcp", "plugin")
SNIPPET = "hermes-mcp-server.yaml"  # in the data directory: the lines for the profile's config.yaml


def hermes_home(given: Path | None = None) -> Path:
    return Path(given or os.environ.get("HERMES_HOME") or Path.home() / ".hermes").expanduser()


def hermes_snippet(data_dir: Path) -> str:
    """The MCP server entry for a Hermes config.yaml (a JSON string or list is the same text in YAML)."""
    # The adapter waits at most 280 seconds. Hermes can end the prompt earlier. The Codex hooks' tools are left
    # out: in Hermes the provider recalls before a turn and tells of changes after a tool.
    args = ["-m", "agents_memory_ledger.adapters.mcp", "--agent", "hermes", "--data-dir", str(data_dir),
            "--approval-seconds", "280"]
    return (f"mcp_servers:\n  {SERVER}:\n    command: {json.dumps(sys.executable)}\n    args: {json.dumps(args)}\n"
            '    tools:\n      exclude: ["prefetch_for_prompt", "updates_after_tool"]\n')


def _mcp_entry(text: str) -> str | None:
    """The lines under mcp_servers.agents_memory_ledger in a Hermes config.yaml, or None. Read, never written."""
    # shortcut: reads block-style YAML by indentation (what Hermes writes), so `mcp_servers: {...}` on one line
    # counts as missing; use a YAML parser if this package ever depends on one
    inside, entry, server_depth = False, None, None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent, head = len(line) - len(line.lstrip()), line.split(" #")[0].strip()
        if indent == 0:
            if entry is not None:
                break
            inside = head == "mcp_servers:"
            server_depth = None
        elif inside and entry is None:
            if server_depth is None:
                server_depth = indent
            key, separator, _ = head.partition(":")
            if indent == server_depth and separator and key.strip().strip("\"'") == SERVER:
                entry = [head]
        elif entry is not None:
            if indent <= server_depth:
                break
            entry.append(head)
    return None if entry is None else "\n".join(entry)


def _plain(text: str) -> str:
    return text.replace("\\\\", "\\").replace("\\", "/").casefold()


def _tools_of(target: Path) -> str | None:
    """How the installed plugin was told Hermes gets the tools; None when it is not installed."""
    if not (target / "location.json").is_file():
        return None
    try:  # an installation from before there was a choice: the plugin
        return json.loads(read(target / "location.json")).get("tools", "plugin")
    except ValueError:
        return None


def _plugin_files(data_dir: Path, tools: str) -> dict[str, bytes]:
    """The plugin directory as it should be: the provider, the service's client beside it, and where the
    service is and where the tools come from."""
    files = {name: (_PLUGIN_SOURCE / name).read_bytes() for name in ("__init__.py", "plugin.yaml")}
    files.update({f"am/{name}": (PACKAGE / name).read_bytes() for name in _CLIENT})
    where = {"data_dir": str(data_dir), "command": [sys.executable, "-m", "agents_memory_ledger"], "tools": tools}
    files["location.json"] = (json.dumps(where, indent=2) + "\n").encode("utf-8")
    return files


def _ours(target: Path) -> bool:
    return read(target / "plugin.yaml").startswith(f"name: {PLUGIN}\n") and (target / "location.json").is_file()


def hermes_status(data_dir: Path, home: Path) -> dict:
    target = home / "plugins" / PLUGIN
    tools = _tools_of(target) or "mcp"
    wanted = _plugin_files(data_dir, tools)
    if not target.exists():
        plugin = "missing"
    elif all((target / name).is_file() and (target / name).read_bytes() == data for name, data in wanted.items()):
        plugin = "installed"
    else:
        plugin = "differs"
    config = read(home / "config.yaml")
    active, entry = _PROVIDER.search(config), _mcp_entry(config)
    # the entry is ours when it starts this installation's adapter for this data directory
    same = entry is not None and all(_plain(part) in _plain(entry) for part in (
        sys.executable, str(data_dir), "agents_memory_ledger.adapters.mcp"))
    return {"home": str(home), "plugin": plugin, "active_provider": active.group(1).strip("'\"") if active else None,
            "tools": tools, "mcp_server": "missing" if entry is None else "installed" if same else "differs"}


def hermes_copy_step(data_dir: Path, home: Path, *, replace: bool) -> str:
    action = "replace the entry already there" if replace else "add the entry at the same indentation as the other servers"
    return (f"copy {Path(data_dir) / SNIPPET} into {home / 'config.yaml'}; under an existing mcp_servers key, "
            f"copy only the {SERVER} entry and {action}")


def hermes_provider_step(home: Path, provider: str = PLUGIN) -> str:
    return f"with HERMES_HOME set to {home}, run hermes config set memory.provider {provider}"


def hermes_steps(data_dir: Path, home: Path, status: dict) -> list[str]:
    """What is left for a person to do in the profile: this package does not edit Hermes' config.yaml."""
    steps = []
    if status["tools"] == "mcp" and status["mcp_server"] != "installed":
        steps.append(hermes_copy_step(data_dir, home, replace=status["mcp_server"] == "differs"))
    if status["tools"] == "plugin" and status["mcp_server"] != "missing":
        steps.append(f"take the {SERVER} entry out of mcp_servers in {home / 'config.yaml'}: with it Hermes has the "
                     "memory tools twice")
    if status["active_provider"] != PLUGIN:
        steps.append(hermes_provider_step(home))
    return steps


def install_hermes(data_dir: Path, home: Path, tools: str | None = None) -> dict:
    """*tools*: "mcp" or "plugin" (HERMES_TOOLS); None keeps what an installed plugin has, else "mcp"."""
    target = home / "plugins" / PLUGIN
    tools = tools or _tools_of(target) or "mcp"
    if tools not in HERMES_TOOLS:
        raise ValueError(f"tools is one of {', '.join(HERMES_TOOLS)}")
    if target.exists():
        if not _ours(target):
            raise RuntimeError(f"{target} exists and is not this plugin: move it away first")
        shutil.rmtree(target)
    for name, data in _plugin_files(data_dir, tools).items():
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        (target / name).write_bytes(data)
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    if tools == "mcp":
        (Path(data_dir) / SNIPPET).write_text(hermes_snippet(data_dir), encoding="utf-8")
    else:
        (Path(data_dir) / SNIPPET).unlink(missing_ok=True)
    remember(data_dir, "hermes", home)
    status = hermes_status(data_dir, home)
    previous = status["active_provider"] if status["active_provider"] not in (None, PLUGIN) else "<the provider used before>"
    approvals = ("A rewrite or deletion is asked about by the memory tools' MCP server, through Hermes' MCP "
                 "elicitation support." if tools == "mcp" else
                 "A rewrite or deletion is asked about in Hermes' approval prompt. That needs a Hermes whose prompt "
                 "hands the approved arguments back to the tool (approved_args); without it they are refused, and "
                 "`agents-memory-ledger agents install hermes --tools mcp` uses Hermes' MCP elicitation support.")
    return {**status, "next": "; ".join([*hermes_steps(data_dir, home, status), "restart Hermes"]) + ".",
            "rollback": hermes_provider_step(home, previous), "approvals": approvals}


def remove_hermes(data_dir: Path, home: Path) -> dict:
    target = home / "plugins" / PLUGIN
    if target.exists():
        if not _ours(target):
            raise RuntimeError(f"{target} is not this plugin: nothing was removed")
        shutil.rmtree(target)
    (Path(data_dir) / SNIPPET).unlink(missing_ok=True)
    remember(data_dir, "hermes", None)
    status = hermes_status(data_dir, home)
    left = []
    if status["active_provider"] == PLUGIN:
        left.append(hermes_provider_step(home, "<the provider used before>"))
    if status["mcp_server"] != "missing":
        left.append(f"take the {SERVER} entry out of mcp_servers in {home / 'config.yaml'}")
    if left:
        status["next"] = "; ".join(left)
    return status


def own_memory(home: Path) -> str | None:
    """How to turn off Hermes' MEMORY.md and USER.md while either is on (they stay on beside any memory provider
    until both are turned off), or None. Read only."""
    text = read(Path(home) / "config.yaml").replace("\r\n", "\n")
    on = [key for key in ("memory_enabled", "user_profile_enabled")
          if not re.search(rf"(?mi)^memory:[ \t]*\n(?:[ \t]+.*\n)*?[ \t]+{key}:[ \t]*(false|no|off)\b", text)]
    commands = " and ".join(f"hermes config set memory.{key} false" for key in on)
    return (f"move what MEMORY.md and USER.md hold into the shared memory, then with HERMES_HOME set to {home}, "
            f"run {commands}") if on else None
