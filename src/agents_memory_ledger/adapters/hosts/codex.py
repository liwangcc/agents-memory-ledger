"""Codex: this package's MCP server in its config.toml, and the before-turn, before-tool, after-tool, end-of-turn and
after-compaction hooks in its hooks.json."""
from __future__ import annotations

import base64
import json
import os
import re
import shlex
import sys
import tomllib
from pathlib import Path

from .common import CODEX_HOOK, SERVER, UNQUOTED, hook_events, hooks_of, parsed, read, remember, write


BRIDGE = "hermes_shared_memory"  # memory/shared-mcp, which this replaces: both registered would recall twice
HOOK = {"type": "mcp_tool", "server": SERVER, "tool": "prefetch_for_prompt",
        "input": {"prompt": "${prompt}", "session_id": "${session_id}", "turn_id": "${turn_id}"}, "timeout": 8,
        "statusMessage": "Recalling shared memory"}
# after every tool: a change to a fact recalled for the turn's message, and what bears on what the tool just did, are put
# before the model's next request; the tool's turn tells a subagent's tools (under the parent's session id) apart, and they
# are told nothing. Codex fills a value that is one placeholder in with its type: the tool's input stays an object
AFTER_TOOL = {"type": "mcp_tool", "server": SERVER, "tool": "updates_after_tool",
              "input": {"session_id": "${session_id}", "turn_id": "${turn_id}", "cwd": "${cwd}",
                        "tool_name": "${tool_name}", "tool_input": "${tool_input}"}, "timeout": 8}
# before each call to a memory tool: Codex's permission mode for that call. Under approval policy never Codex puts an
# approval to no one, so the adapter runs that call's rewrite or deletion unasked instead of having it declined
BEFORE_TOOL = {"type": "mcp_tool", "server": SERVER, "tool": "permission_mode_before_tool",
               "input": {"tool_use_id": "${tool_use_id}", "permission_mode": "${permission_mode}"}, "timeout": 8}
_EVENT_TOOLS = {"UserPromptSubmit": HOOK["tool"], "PreToolUse": BEFORE_TOOL["tool"],  # Codex's events we hook
                "PostToolUse": AFTER_TOOL["tool"], "Stop": "", "SessionStart": ""}  # the last two never were of type mcp_tool
# Codex names an MCP tool mcp__<server>__<tool> to its hooks, and at SessionStart matches what started it: a compaction
# starts a session's context over. At its other events it runs a hook whatever its matcher says
_MATCHERS = {"PreToolUse": f"^mcp__{SERVER}__", "PostToolUse": "", "SessionStart": "compact"}


def codex_home(given: Path | None = None) -> Path:
    return Path(given or os.environ.get("CODEX_HOME") or Path.home() / ".codex").expanduser()


def _server(data_dir: Path) -> dict:
    return {"command": sys.executable,
            "args": ["-m", "agents_memory_ledger.adapters.mcp", "--agent", "codex", "--data-dir", str(data_dir)],
            "tool_timeout_sec": 115,  # above the adapter's 90 seconds for an approval
            # Codex does not ask before these tools run: a rewrite or deletion is asked about by the adapter
            # itself, with a preview of the exact change, and asking twice helps nobody.
            "default_tools_approval_mode": "approve"}


def _config(home: Path) -> dict:
    """Codex's config.toml. A ValueError names it where it is no TOML, or its servers are laid out otherwise."""
    settings = parsed(home / "config.toml", tomllib.loads, "TOML")
    if not isinstance(settings.get("mcp_servers", {}), dict):
        raise ValueError(f"{home / 'config.toml'}: mcp_servers is not laid out as Codex reads it. Correct it by hand")
    return settings


def _hooks(path: Path) -> dict:
    data = parsed(path, json.loads, "JSON")
    hook_events(path, data, "hooks", tuple(_EVENT_TOOLS)).setdefault("UserPromptSubmit", [])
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
            "PreToolUse": hook, "PostToolUse": AFTER_TOOL, "Stop": hook, "SessionStart": hook}


def _with_hook(groups: list, event: str, server: str, ours: dict | None) -> list:
    """*event*'s *groups* with the hook of our group *ours* for our hook, or without it for None. It keeps its place, beside
    the user's own in a group of theirs too, unless that group is for other tools: Codex trusts a hook by where it stands,
    and one that moved does not run until it is trusted again. What has another shape is not ours, and stays."""
    def is_ours(hook) -> bool:
        return isinstance(hook, dict) and (hook.get("server") == server and hook.get("tool") == _EVENT_TOOLS[event]
                                           or server == SERVER and CODEX_HOOK in str(hook.get("command", "")))

    kept = []
    for group in groups:
        if not any(map(is_ours, hooks_of(group))):
            kept.append(group)
            continue
        if ours and not _runs(group, event) and all(map(is_ours, group["hooks"])):  # ours alone, for other tools
            kept.append(ours)
            ours = None
            continue
        hooks = []
        for hook in group["hooks"]:
            if not is_ours(hook):
                hooks.append(hook)
            elif ours and _runs(group, event):
                hooks += ours["hooks"]
                ours = None
        if hooks:
            kept.append({**group, "hooks": hooks})
    return [*kept, ours] if ours else kept


def _runs(group: dict, event: str) -> bool:
    """Whether Codex runs *group*'s hooks at every *event* that ours are for."""
    matcher = group.get("matcher") or "*"
    return event not in _MATCHERS or matcher == (_MATCHERS[event] or "*") or matcher == ".*" and not _MATCHERS[event]


def _set_codex(home: Path, entry: dict | None, server: str = SERVER, hooks_wanted: dict | None = None) -> None:
    """Make *server*'s registration and hooks in Codex's settings be *entry* and *hooks_wanted*, or absent for
    None: our hooks of either kind (mcp_tool, or the command) are taken out, and the new one stands where one was."""
    config, hooks = home / "config.toml", home / "hooks.json"
    _config(home)
    text, data = read(config), _hooks(hooks)  # both read before either is written
    table = re.compile(rf"(?ms)^\[mcp_servers\.{server}(?:\.[^\]\n]+)?\][ \t]*\n.*?(?=^\[|\Z)")
    updated = table.sub("", text).rstrip("\n")
    if entry is not None:
        block = f"[mcp_servers.{server}]\n" + "".join(f"{key} = {json.dumps(value)}\n" for key, value in entry.items())
        updated = (updated + "\n\n" if updated else "") + block
    elif updated:
        updated += "\n"
    try:
        safe = tomllib.loads(updated).get("mcp_servers", {}).get(server) == entry
    except tomllib.TOMLDecodeError:  # our section is written in a way that the pattern above does not know
        safe = False
    if not safe:
        raise RuntimeError(f"{config} could not be changed safely: edit [mcp_servers.{server}] by hand")
    if updated != text:
        write(config, updated)
    for event in _EVENT_TOOLS:
        ours = None
        if entry is not None:
            hook = (hooks_wanted or {})[event]
            ours = {**({"matcher": _MATCHERS[event]} if _MATCHERS.get(event) else {}),
                    "hooks": [{**hook, "server": server} if hook["type"] == "mcp_tool" else hook]}
        groups = _with_hook(data["hooks"].get(event, []), event, server, ours)
        if groups or event in data["hooks"]:
            data["hooks"][event] = groups
    rendered = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    if rendered != read(hooks) and (entry is not None or hooks.is_file()):
        write(hooks, rendered)


def codex_hooks_lost(data_dir: Path, home: Path) -> list[str]:
    """The events without our hook, or with one that is not as this version writes it."""
    hooks = _hooks(home / "hooks.json")["hooks"]
    return [event for event, ours in codex_hooks(data_dir).items()
            if not any(ours in hooks_of(group) and _runs(group, event) for group in hooks.get(event, []))]


def codex_status(data_dir: Path, home: Path) -> dict:
    servers = _config(home).get("mcp_servers", {})
    registered = servers.get(SERVER)
    return {"home": str(home),
            "mcp_server": "missing" if registered is None else "installed" if registered == _server(data_dir) else "differs",
            "hook": not codex_hooks_lost(data_dir, home),
            "older_bridge_registered": BRIDGE in servers}


def install_codex(data_dir: Path, home: Path) -> dict:
    _set_codex(home, _server(data_dir), hooks_wanted=codex_hooks(data_dir))
    remember(data_dir, "codex", home)
    return {**codex_status(data_dir, home),
            "next": "Restart Codex (or refresh its tools) and trust the new UserPromptSubmit, PreToolUse, "
                    "PostToolUse, Stop and SessionStart hooks in /hooks.",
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
        features = _config(Path(home)).get("features")
    except ValueError:
        return None
    return f"set memories = false under [features] in {Path(home) / 'config.toml'}" \
        if isinstance(features, dict) and features.get("memories") is True else None
