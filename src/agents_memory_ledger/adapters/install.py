"""Registering the adapters with their agents and taking them out again: Codex's MCP server and its before-turn
and after-tool hooks (config.toml, hooks.json), and the Hermes provider plugin (a directory in the profile) with,
when Hermes gets the memory tools from the MCP server, the lines for its config.yaml. Installing twice changes
nothing the second time, so it also repairs a registration another tool overwrote. Everything else in an agent's
settings is left as it is; Hermes' config.yaml is read and never written."""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tomllib
from pathlib import Path

SERVER = "agents_memory_ledger"
PLUGIN = "agents-memory-ledger"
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
CODEX_HOOK = "agents_memory_ledger.adapters.codex_hook"  # the before-turn hook as a command, which reads the whole event
_EVENT_TOOLS = {"UserPromptSubmit": HOOK["tool"], "PreToolUse": BEFORE_TOOL["tool"],  # Codex's events we hook
                "PostToolUse": AFTER_TOOL["tool"]}
_MATCHERS = {"PreToolUse": f"^mcp__{SERVER}__"}  # Codex names an MCP tool mcp__<server>__<tool> to its hooks
_UNQUOTED = re.compile(r'[\s"&<>()@^|%!]')  # what cmd.exe /C would need quotes for, which it cannot take inside
_PROVIDER = re.compile(r"(?m)^memory:[ \t]*\n(?:[ \t]+.*\n)*?[ \t]+provider:[ \t]*([^\s#]+)")
_PACKAGE = Path(__file__).resolve().parent.parent
_PLUGIN_SOURCE = Path(__file__).with_name("hermes_plugin")
_CLIENT = ("__init__.py", "client.py", "lifecycle.py", "config.py", "host.py")  # what client.py imports, no more


def codex_home(given: Path | None = None) -> Path:
    return Path(given or os.environ.get("CODEX_HOME") or Path.home() / ".codex").expanduser()


def hermes_home(given: Path | None = None) -> Path:
    return Path(given or os.environ.get("HERMES_HOME") or Path.home() / ".hermes").expanduser()


def _write(path: Path, text: str) -> None:
    """Replace *path*, keeping what it held before the first change as <name>.agents-memory-ledger.bak."""
    path.parent.mkdir(parents=True, exist_ok=True)
    backup = path.with_name(path.name + ".agents-memory-ledger.bak")
    if path.is_file() and not backup.exists():
        shutil.copy2(path, backup)
    temporary = path.with_name(path.name + ".agents-memory-ledger.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def installed(data_dir: Path) -> dict:
    """The agents an adapter was installed for from this data directory, with the directory it went into: what
    the doctor holds a missing registration against (another tool rewriting an agent's settings loses it)."""
    try:
        return json.loads(_read(Path(data_dir) / "agents.json") or "{}")
    except ValueError:
        return {}


def _remember(data_dir: Path, agent: str, home: Path | None) -> None:
    known = installed(data_dir)
    if home is None:
        known.pop(agent, None)
    else:
        known[agent] = str(home)
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    (Path(data_dir) / "agents.json").write_text(json.dumps(known, indent=2) + "\n", encoding="utf-8")


# -- Codex ------------------------------------------------------------------------------------------------------

def _server(data_dir: Path) -> dict:
    return {"command": sys.executable,
            "args": ["-m", "agents_memory_ledger.adapters.mcp", "--agent", "codex", "--data-dir", str(data_dir)],
            "tool_timeout_sec": 115,  # above the adapter's 90 seconds for an approval
            # Codex does not ask before these tools run: a rewrite or deletion is asked about by the adapter
            # itself, with a preview of the exact change, and asking twice helps nobody.
            "default_tools_approval_mode": "approve"}


def _hooks(path: Path) -> dict:
    data = json.loads(_read(path) or "{}")
    data.setdefault("hooks", {}).setdefault("UserPromptSubmit", [])
    return data


def _prompt_hook(data_dir: Path) -> dict:
    """Codex's UserPromptSubmit hook. As a command it gets the whole event, with agent_id for a subagent's task, which
    a hook of type mcp_tool cannot ask for (a placeholder for an absent field fails it). Codex runs a command through
    cmd.exe /C on Windows: a path with a space or a shell character gets the mcp_tool hook instead, which recalls for
    a subagent's task as for any prompt."""
    if _UNQUOTED.search(f"{sys.executable}{data_dir}"):
        return HOOK
    return {"type": "command", "command": f"{sys.executable} -m {CODEX_HOOK} --agent codex --data-dir {data_dir}",
            "timeout": 8, "statusMessage": "Recalling shared memory"}


def codex_hooks(data_dir: Path) -> dict:
    """Codex's hooks.json event -> our hook in it."""
    return {"UserPromptSubmit": _prompt_hook(data_dir), "PreToolUse": BEFORE_TOOL, "PostToolUse": AFTER_TOOL}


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
    text = _read(config)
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
        _write(config, updated)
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
    if rendered != _read(hooks) and (entry is not None or hooks.is_file()):
        _write(hooks, rendered)


def codex_status(data_dir: Path, home: Path) -> dict:
    servers = tomllib.loads(_read(home / "config.toml")).get("mcp_servers", {})
    registered = servers.get(SERVER)
    hooks = _hooks(home / "hooks.json")["hooks"]
    return {"home": str(home),
            "mcp_server": "missing" if registered is None else "installed" if registered == _server(data_dir) else "differs",
            "hook": all(any(hook == ours for group in hooks.get(event, []) for hook in group.get("hooks", []))
                        for event, ours in codex_hooks(data_dir).items()),
            "older_bridge_registered": BRIDGE in servers}


def install_codex(data_dir: Path, home: Path) -> dict:
    _set_codex(home, _server(data_dir), hooks_wanted=codex_hooks(data_dir))
    _remember(data_dir, "codex", home)
    return {**codex_status(data_dir, home),
            "next": "Restart Codex (or refresh its tools) and trust the new UserPromptSubmit, PreToolUse and "
                    "PostToolUse hooks in /hooks.",
            "approvals": "Codex runs these tools without its own prompt (default_tools_approval_mode = approve); "
                         "a rewrite or deletion is asked about by the adapter, with a preview of the change, and "
                         "runs unasked under approval policy never (full access)."}


def remove_codex(data_dir: Path, home: Path) -> dict:
    _set_codex(home, None)
    _remember(data_dir, "codex", None)
    return codex_status(data_dir, home)


def remove_bridge(data_dir: Path, home: Path) -> dict:
    """Take the older shared-memory bridge out of Codex: its server and its before-turn hook. What they were is
    in the .agents-memory-ledger.bak files."""
    _set_codex(home, None, BRIDGE)
    return codex_status(data_dir, home)


# -- Hermes -----------------------------------------------------------------------------------------------------

# Where Hermes gets the memory tools. "mcp": from this package's MCP server, which asks the person itself through
# Hermes' question prompt. "plugin": from the provider plugin, whose approvals need a Hermes that
# hands the approved arguments back to the tool (approved_args: not in upstream Hermes).
HERMES_TOOLS = ("mcp", "plugin")
SNIPPET = "hermes-mcp-server.yaml"  # in the data directory: the lines for the profile's config.yaml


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
        return json.loads(_read(target / "location.json")).get("tools", "plugin")
    except ValueError:
        return None


def _plugin_files(data_dir: Path, tools: str) -> dict[str, bytes]:
    """The plugin directory as it should be: the provider, the service's client beside it, and where the
    service is and where the tools come from."""
    files = {name: (_PLUGIN_SOURCE / name).read_bytes() for name in ("__init__.py", "plugin.yaml")}
    files.update({f"am/{name}": (_PACKAGE / name).read_bytes() for name in _CLIENT})
    where = {"data_dir": str(data_dir), "command": [sys.executable, "-m", "agents_memory_ledger"], "tools": tools}
    files["location.json"] = (json.dumps(where, indent=2) + "\n").encode("utf-8")
    return files


def _ours(target: Path) -> bool:
    return _read(target / "plugin.yaml").startswith(f"name: {PLUGIN}\n") and (target / "location.json").is_file()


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
    config = _read(home / "config.yaml")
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
    _remember(data_dir, "hermes", home)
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
    _remember(data_dir, "hermes", None)
    status = hermes_status(data_dir, home)
    left = []
    if status["active_provider"] == PLUGIN:
        left.append(hermes_provider_step(home, "<the provider used before>"))
    if status["mcp_server"] != "missing":
        left.append(f"take the {SERVER} entry out of mcp_servers in {home / 'config.yaml'}")
    if left:
        status["next"] = "; ".join(left)
    return status
