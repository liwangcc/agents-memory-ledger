"""Codex: this package's MCP server in its config.toml, and the before-turn, before-tool and after-tool hooks in
its hooks.json."""
from __future__ import annotations

import base64
import json
import os
import re
import shlex
import sys
import tomllib
from pathlib import Path

from .common import CODEX_HOOK, SERVER, UNQUOTED, read, remember, write


BRIDGE = "hermes_shared_memory"  # memory/shared-mcp, which this replaces: both registered would recall twice
HOOK = {"type": "mcp_tool", "server": SERVER, "tool": "prefetch_for_prompt",
        "input": {"prompt": "${prompt}", "session_id": "${session_id}", "turn_id": "${turn_id}"}, "timeout": 8,
        "statusMessage": "Recalling shared memory"}
# after every tool: a change to a fact recalled for the turn's message is put before the model's next request; the
# tool's turn tells a subagent's tools (under the parent's session id) apart, and they are told nothing
AFTER_TOOL = {"type": "mcp_tool", "server": SERVER, "tool": "updates_after_tool",
              "input": {"session_id": "${session_id}", "turn_id": "${turn_id}"}, "timeout": 8}
# before each call to a memory tool: Codex's permission mode for that call. Under approval policy never Codex puts an
# approval to no one, so the adapter runs that call's rewrite or deletion unasked instead of having it declined
BEFORE_TOOL = {"type": "mcp_tool", "server": SERVER, "tool": "permission_mode_before_tool",
               "input": {"tool_use_id": "${tool_use_id}", "permission_mode": "${permission_mode}"}, "timeout": 8}
_EVENT_TOOLS = {"UserPromptSubmit": HOOK["tool"], "PreToolUse": BEFORE_TOOL["tool"],  # Codex's events we hook
                "PostToolUse": AFTER_TOOL["tool"]}
_MATCHERS = {"PreToolUse": f"^mcp__{SERVER}__"}  # Codex names an MCP tool mcp__<server>__<tool> to its hooks


def codex_home(given: Path | None = None) -> Path:
    return Path(given or os.environ.get("CODEX_HOME") or Path.home() / ".codex").expanduser()


def _server(data_dir: Path) -> dict:
    return {"command": sys.executable,
            "args": ["-m", "agents_memory_ledger.adapters.mcp", "--agent", "codex", "--data-dir", str(data_dir)],
            "tool_timeout_sec": 115,  # above the adapter's 90 seconds for an approval
            # Codex does not ask before these tools run: a rewrite or deletion is asked about by the adapter
            # itself, with a preview of the exact change, and asking twice helps nobody.
            "default_tools_approval_mode": "approve"}


def _hooks(path: Path) -> dict:
    data = json.loads(read(path) or "{}")
    data.setdefault("hooks", {}).setdefault("UserPromptSubmit", [])
    return data


def _hook_command(data_dir: Path) -> str:
    args = [sys.executable, "-m", CODEX_HOOK, "--agent", "codex", "--data-dir", str(data_dir)]
    if os.name != "nt":
        return shlex.join(args)
    if not UNQUOTED.search("".join(args)):
        return " ".join(args)
    # cmd.exe expands %variables% even in quotes. Keep paths out of its command language.
    def path_arg(value):
        encoded = base64.b64encode(value.encode("utf-8")).decode("ascii")
        return f"([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{encoded}')))"

    return (f'powershell.exe -NoProfile -NonInteractive -Command "& {path_arg(sys.executable)} '
            f'-m {CODEX_HOOK} --agent codex --data-dir {path_arg(str(data_dir))}; exit $LASTEXITCODE"')


def codex_hooks(data_dir: Path) -> dict:
    """Codex supplies the trusted prompt and permission events on the command's stdin."""
    hook = {"type": "command", "command": _hook_command(data_dir), "timeout": 8}
    return {"UserPromptSubmit": {**hook, "statusMessage": "Recalling shared memory"},
            "PreToolUse": hook, "PostToolUse": AFTER_TOOL}


def _without_hook(groups: list, server: str, tool: str) -> list:
    kept = []
    for group in groups:
        inner = [hook for hook in group.get("hooks", [])
                 if not (hook.get("server") == server and hook.get("tool") == tool)
                 and not (server == SERVER and CODEX_HOOK in str(hook.get("command", "")))]
        if inner or not group.get("hooks"):
            kept.append({**group, "hooks": inner} if group.get("hooks") else group)
    return kept


def _set_codex(home: Path, entry: dict | None, server: str = SERVER, hooks_wanted: dict | None = None) -> None:
    """Make *server*'s registration and hooks in Codex's settings be *entry* and *hooks_wanted*, or absent for
    None: our hooks of either kind (mcp_tool, or the command) are taken out first."""
    config = home / "config.toml"
    text = read(config)
    table = re.compile(rf"(?ms)^\[mcp_servers\.{server}(?:\.[^\]\n]+)?\][ \t]*\n.*?(?=^\[|\Z)")
    updated = table.sub("", text).rstrip("\n")
    if entry is not None:
        block = f"[mcp_servers.{server}]\n" + "".join(f"{key} = {json.dumps(value)}\n" for key, value in entry.items())
        updated = (updated + "\n\n" if updated else "") + block
    elif updated:
        updated += "\n"
    if tomllib.loads(updated).get("mcp_servers", {}).get(server) != entry:
        raise RuntimeError(f"{config} could not be changed safely: edit [mcp_servers.{server}] by hand")
    if updated != text:
        write(config, updated)
    hooks = home / "hooks.json"
    data = _hooks(hooks)
    for event, tool in _EVENT_TOOLS.items():
        groups = _without_hook(data["hooks"].get(event, []), server, tool)
        if entry is not None:
            ours = (hooks_wanted or {})[event]
            groups.append({**({"matcher": _MATCHERS[event]} if event in _MATCHERS else {}),
                           "hooks": [{**ours, "server": server} if ours["type"] == "mcp_tool" else ours]})
        if groups or event in data["hooks"]:
            data["hooks"][event] = groups
    rendered = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    if rendered != read(hooks) and (entry is not None or hooks.is_file()):
        write(hooks, rendered)


def codex_status(data_dir: Path, home: Path) -> dict:
    servers = tomllib.loads(read(home / "config.toml")).get("mcp_servers", {})
    registered = servers.get(SERVER)
    hooks = _hooks(home / "hooks.json")["hooks"]
    return {"home": str(home),
            "mcp_server": "missing" if registered is None else "installed" if registered == _server(data_dir) else "differs",
            "hook": all(any(hook == ours for group in hooks.get(event, []) for hook in group.get("hooks", []))
                        for event, ours in codex_hooks(data_dir).items()),
            "older_bridge_registered": BRIDGE in servers}


def install_codex(data_dir: Path, home: Path) -> dict:
    _set_codex(home, _server(data_dir), hooks_wanted=codex_hooks(data_dir))
    remember(data_dir, "codex", home)
    return {**codex_status(data_dir, home),
            "next": "Restart Codex (or refresh its tools) and trust the new UserPromptSubmit, PreToolUse and "
                    "PostToolUse hooks in /hooks.",
            "approvals": "Codex runs these tools without its own prompt (default_tools_approval_mode = approve); "
                         "a rewrite or deletion is asked about by the adapter, with a preview of the change, and "
                         "runs unasked under approval policy never (full access)."}


def remove_codex(data_dir: Path, home: Path) -> dict:
    _set_codex(home, None)
    remember(data_dir, "codex", None)
    return codex_status(data_dir, home)


def remove_bridge(data_dir: Path, home: Path) -> dict:
    """Take the older shared-memory bridge out of Codex: its server and its before-turn hook. What they were is
    in the .agents-memory-ledger.bak files."""
    _set_codex(home, None, BRIDGE)
    return codex_status(data_dir, home)


def own_memory(home: Path) -> str | None:
    """How to turn off Codex's memories feature while it is on beside this memory (off unless turned on), or None.
    Read only."""
    try:
        features = tomllib.loads(read(Path(home) / "config.toml")).get("features", {})
    except tomllib.TOMLDecodeError:
        return None
    return f"set memories = false under [features] in {Path(home) / 'config.toml'}" \
        if features.get("memories") is True else None
