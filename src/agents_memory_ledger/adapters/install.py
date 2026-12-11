"""Registering the adapters with their agents and taking them out again: Codex's MCP server and its before-turn
and after-tool hooks (config.toml, hooks.json), the Hermes provider plugin (a directory in the profile) with,
when Hermes gets the memory tools from the MCP server, the lines for its config.yaml, the OpenCode plugin (which
registers its own MCP server), ZCode's recall, permission and fact-update process hooks, DeepSeek Harness' plugin with
the lines for its cordis.patch.yml, and Antigravity's MCP server and before-call hook (mcp_config.json, hooks.json). Installing twice changes nothing the second time, so it also repairs a registration another tool
overwrote. Everything else in an agent's settings is left as it is; Hermes' config.yaml, OpenCode's opencode.json and
dsh's cordis.patch.yml are never written."""
from __future__ import annotations

import json
import os
import re
import shlex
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
_OPENCODE_SOURCE = Path(__file__).with_name("opencode_plugin")
_CLIENT = ("__init__.py", "client.py", "lifecycle.py", "config.py", "host.py")  # what client.py imports, no more


def codex_home(given: Path | None = None) -> Path:
    return Path(given or os.environ.get("CODEX_HOME") or Path.home() / ".codex").expanduser()


def hermes_home(given: Path | None = None) -> Path:
    return Path(given or os.environ.get("HERMES_HOME") or Path.home() / ".hermes").expanduser()


def opencode_home(given: Path | None = None) -> Path:
    """OpenCode's global configuration directory: XDG_CONFIG_HOME/opencode, else ~/.config/opencode, Windows too."""
    base = os.environ.get("XDG_CONFIG_HOME")
    return Path(given or (Path(base) / "opencode" if base else Path.home() / ".config" / "opencode")).expanduser()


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


# -- OpenCode ---------------------------------------------------------------------------------------------------

def _opencode_files(data_dir: Path) -> dict[str, bytes]:
    """The plugin directory as it should be: the plugin, and where the service and the MCP server's Python are."""
    files = {name: (_OPENCODE_SOURCE / name).read_bytes() for name in ("server.js", "package.json")}
    where = {"data_dir": str(data_dir), "python": sys.executable}
    files["settings.json"] = (json.dumps(where, indent=2) + "\n").encode("utf-8")
    return files


def _ours_opencode(target: Path) -> bool:
    try:
        return json.loads(_read(target / "package.json")).get("name") == f"{PLUGIN}-opencode"
    except ValueError:
        return False


def opencode_status(data_dir: Path, home: Path) -> dict:
    target = home / "plugins" / PLUGIN
    wanted = _opencode_files(data_dir)
    if not target.exists():
        plugin = "missing"
    elif all((target / name).is_file() and (target / name).read_bytes() == data for name, data in wanted.items()):
        plugin = "installed"
    else:
        plugin = "differs"
    return {"home": str(home), "plugin": plugin}


def install_opencode(data_dir: Path, home: Path) -> dict:
    target = home / "plugins" / PLUGIN
    if target.exists():
        if not _ours_opencode(target):
            raise RuntimeError(f"{target} exists and is not this plugin: move it away first")
        shutil.rmtree(target)
    for name, data in _opencode_files(data_dir).items():
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        (target / name).write_bytes(data)
    _remember(data_dir, "opencode", home)
    return {**opencode_status(data_dir, home),
            "next": "OpenCode 2 loads the plugin from its plugins directory by itself (or run `opencode service "
                    f"restart`); the plugin registers the {SERVER} MCP server.",
            "approvals": "A rewrite or deletion is asked about in OpenCode's own permission prompt (allow once or "
                         "reject), which OpenCode's auto mode allows unasked."}


def remove_opencode(data_dir: Path, home: Path) -> dict:
    target = home / "plugins" / PLUGIN
    if target.exists():
        if not _ours_opencode(target):
            raise RuntimeError(f"{target} is not this plugin: nothing was removed")
        shutil.rmtree(target)
    _remember(data_dir, "opencode", None)
    return opencode_status(data_dir, home)


# -- ZCode ------------------------------------------------------------------------------------------------------

_ZCODE_EVENTS = {"UserPromptSubmit": "recall before a turn", "PreToolUse": "permission mode before a Ledger tool",
                 "PostToolUse": "fact updates after a tool"}
_ZCODE_MATCHER = f"mcp__{SERVER}__.*"
_ZCODE_ARGS = ["-m", CODEX_HOOK, "--agent", "zcode"]


def zcode_config(data_dir: Path, given: Path | None = None) -> Path:
    """The ZCode config to install into: the one given, else the one installed into from here, else the user's own."""
    chosen = given or installed(data_dir).get("zcode") or Path.home() / ".zcode" / "cli" / "config.json"
    return Path(chosen).expanduser().resolve()


def _zcode_hook(data_dir: Path, event: str) -> dict:
    # ZCode's process runner passes argv without a shell. The command reads the event on stdin and answers in Codex's
    # shape (hookSpecificOutput.additionalContext), which ZCode takes for both events, under ZCode's own agent name.
    # After a tool it runs for every tool: no status line, and a shorter wait than the recall's.
    hook = {"type": "process", "command": sys.executable, "args": [*_ZCODE_ARGS, "--data-dir", str(data_dir)],
            "enabled": True}
    if event == "PreToolUse":
        return {**hook, "timeoutMs": 15000}
    if event == "PostToolUse":
        return {**hook, "timeoutMs": 8000}
    return {**hook, "timeoutMs": 15000, "statusMessage": "Recalling shared memory"}


def _zcode_groups(settings: dict, event: str) -> list:
    return settings.get("hooks", {}).get("events", {}).get(event, [])


def _ours_zcode(hook: dict) -> bool:
    return hook.get("type") == "process" and (hook.get("args") or [])[:len(_ZCODE_ARGS)] == _ZCODE_ARGS


def zcode_hook_check(data_dir: Path, config: Path) -> tuple[str, list[str]]:
    if not config.exists():
        return "missing", ["config file not found"]
    settings = json.loads(_read(config) or "{}")
    problems = []
    missing = 0
    for event, label in _ZCODE_EVENTS.items():
        ours = [(group, hook) for group in _zcode_groups(settings, event) for hook in group["hooks"] if _ours_zcode(hook)]
        prefix = f"{event} ({label}): "
        if not ours:
            problems.append(prefix + "Ledger hook missing")
            missing += 1
        elif len(ours) > 1:
            problems.append(prefix + f"Ledger hook registered {len(ours)} times")
        else:
            group, hook = ours[0]
            if event == "PreToolUse" and group.get("matcher") != _ZCODE_MATCHER:
                problems.append(prefix + "matcher must select Ledger tools")
            if hook.get("enabled") is not True:
                problems.append(prefix + "Ledger hook not enabled")
            wrong = [key for key, value in _zcode_hook(data_dir, event).items()
                     if key != "enabled" and hook.get(key) != value]
            if wrong:
                problems.append(prefix + "settings differ from this installation: " + ", ".join(wrong))
    if missing < len(_ZCODE_EVENTS) and settings["hooks"].get("enabled") is not True:
        problems.insert(0, "hooks.enabled is not true; ZCode hooks are off")
    state = "missing" if missing == len(_ZCODE_EVENTS) else "differs" if problems else "installed"
    return state, problems


def zcode_status(data_dir: Path, config: Path) -> dict:
    state, _ = zcode_hook_check(data_dir, config)
    return {"config": str(config), "hook": state}


def _set_zcode(config: Path, data_dir: Path | None) -> None:
    """Make our hooks in ZCode's config those of *data_dir*, or absent for None. Other hooks stay as they are; an
    unchanged config is not written."""
    settings = json.loads(_read(config) or "{}")
    root = settings.setdefault("hooks", {})
    changed = {}
    for event in _ZCODE_EVENTS:
        original = _zcode_groups(settings, event)
        groups = []
        for group in original:
            hooks = [hook for hook in group["hooks"] if not _ours_zcode(hook)]
            if hooks or not group["hooks"]:
                groups.append({**group, "hooks": hooks})
        if data_dir is not None:
            group = {"hooks": [_zcode_hook(data_dir, event)]}
            if event == "PreToolUse":
                group["matcher"] = _ZCODE_MATCHER
            groups.append(group)
        if groups != original:
            changed[event] = groups
    if not changed and (data_dir is None or root.get("enabled") is True):
        return
    if data_dir is not None:
        root["enabled"] = True
    events = root.setdefault("events", {})
    for event, groups in changed.items():
        if groups:
            events[event] = groups
        else:
            events.pop(event, None)
    _write(config, json.dumps(settings, indent=2, ensure_ascii=False) + "\n")


def install_zcode(data_dir: Path, config: Path) -> dict:
    _set_zcode(config, data_dir)
    _remember(data_dir, "zcode", config)
    return {**zcode_status(data_dir, config), "next": "Trust the hooks in ZCode if this is a workspace config, then "
            "start a new task or use /reload. The MCP server for memory tools is configured separately."}


def remove_zcode(data_dir: Path, config: Path) -> dict:
    _set_zcode(config, None)
    if installed(data_dir).get("zcode") == str(config):
        _remember(data_dir, "zcode", None)
    return zcode_status(data_dir, config)


# -- DeepSeek Harness (dsh) -------------------------------------------------------------------------------------

DSH_PATCH = "dsh-cordis-patch.yml"  # in the data directory: the lines for a cordis.patch.yml, which is never written
_DSH_SOURCE = Path(__file__).with_name("dsh_plugin")
_DSH_FILES = ("index.js", "package.json")


def dsh_home(given: Path | None = None) -> Path:
    return Path(given or os.environ.get("DSH_HOME") or Path.home() / ".dsh").expanduser()


def _quoted(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"  # single-quoted YAML: a Windows path's backslashes stay as they are


def dsh_patch(data_dir: Path, home: Path) -> str:
    """The cordis.patch.yml lines: the memory tools' MCP server, and the plugin by its file URL, which loads the same
    from the home-level patch (every profile) and from one profile's."""
    args = ["-m", "agents_memory_ledger.adapters.mcp", "--agent", "dsh", "--data-dir", str(data_dir)]
    plugin = (Path(home) / PLUGIN / "index.js").resolve().as_uri()
    return ("# Agents' Memory Ledger: the memory tools' MCP server, and the plugin that recalls and asks\n"
            "- insert:\n"
            "    - id: agents-memory-ledger-mcp\n"
            "      name: '@deepseek-ai/dsh-mcp-client'\n"
            f"      config:\n        serverName: {SERVER}\n        transport: stdio\n"
            f"        command: {_quoted(sys.executable)}\n        args: [{', '.join(map(_quoted, args))}]\n"
            f"    - id: {PLUGIN}\n      name: {_quoted(plugin)}\n"
            f"      config:\n        dataDir: {_quoted(str(data_dir))}\n")


def _ours_dsh(target: Path) -> bool:
    try:
        return json.loads(_read(target / "package.json")).get("name") == f"{PLUGIN}-dsh"
    except ValueError:
        return False


def dsh_status(data_dir: Path, home: Path) -> dict:
    """The plugin's copy, and the patch file that mounts it: "installed" when one holds all our lines (read only)."""
    target = home / PLUGIN
    if not target.exists():
        plugin = "missing"
    elif all((target / name).is_file() and (target / name).read_bytes() == (_DSH_SOURCE / name).read_bytes()
             for name in _DSH_FILES):
        plugin = "installed"
    else:
        plugin = "differs"
    lines = [line.strip() for line in dsh_patch(data_dir, home).splitlines()[1:]]
    patch, where = "missing", None
    for path in [home / "cordis.patch.yml", *sorted((home / "profiles").glob("*/cordis.patch.yml"))]:
        text = _read(path)
        held = {line.strip() for line in text.splitlines()}
        if all(line in held for line in lines):
            patch, where = "installed", str(path)
            break
        if f"id: {PLUGIN}" in text and patch == "missing":
            patch, where = "differs", str(path)
    return {"home": str(home), "plugin": plugin, "patch": patch, "patch_file": where}


def install_dsh(data_dir: Path, home: Path) -> dict:
    target = home / PLUGIN
    if target.exists():
        if not _ours_dsh(target):
            raise RuntimeError(f"{target} exists and is not this plugin: move it away first")
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for name in _DSH_FILES:
        (target / name).write_bytes((_DSH_SOURCE / name).read_bytes())
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    (Path(data_dir) / DSH_PATCH).write_text(dsh_patch(data_dir, home), encoding="utf-8")
    _remember(data_dir, "dsh", home)
    status = dsh_status(data_dir, home)
    steps = [] if status["patch"] == "installed" else [
        f"copy {Path(data_dir) / DSH_PATCH} into {home / 'cordis.patch.yml'} (every profile) or a profile's "
        "cordis.patch.yml" + (f", in place of the {PLUGIN} entries in {status['patch_file']}" if status["patch_file"]
                              else "")]
    return {**status, "next": "; ".join([*steps, "restart dsh"]) + ".",
            "approvals": "A rewrite or deletion is asked about in dsh's own approval card; a session whose approval "
                         "policy is never asks no one, and it runs unasked."}


def remove_dsh(data_dir: Path, home: Path) -> dict:
    target = home / PLUGIN
    if target.exists():
        if not _ours_dsh(target):
            raise RuntimeError(f"{target} is not this plugin: nothing was removed")
        shutil.rmtree(target)
    (Path(data_dir) / DSH_PATCH).unlink(missing_ok=True)
    _remember(data_dir, "dsh", None)
    status = dsh_status(data_dir, home)
    if status["patch_file"]:
        status["next"] = f"take the {PLUGIN} entries out of {status['patch_file']}, then restart dsh"
    return status


# -- Antigravity ------------------------------------------------------------------------------------------------

ANTIGRAVITY_HOOK = f"{PLUGIN}-recall"  # our entry in Antigravity's hooks.json


def antigravity_home(given: Path | None = None) -> Path:
    """Antigravity's global configuration directory, where its mcp_config.json and hooks.json are."""
    return Path(given or Path.home() / ".gemini" / "config").expanduser()


def antigravity_entries(data_dir: Path) -> tuple[dict, dict]:
    """Our server in mcp_config.json and our entry in hooks.json. Antigravity runs the hook's command line as written:
    a path with a space or a shell character is refused rather than quoted for a shell not known here."""
    if _UNQUOTED.search(f"{sys.executable}{data_dir}"):
        raise ValueError(f"{sys.executable} or {data_dir} holds a space or a shell character, which Antigravity's "
                         "command hook cannot be given as written: install to paths without them")
    server = {"command": sys.executable,
              "args": ["-m", "agents_memory_ledger.adapters.mcp", "--agent", "antigravity", "--data-dir", str(data_dir)]}
    command = f"{sys.executable} -m agents_memory_ledger.adapters.antigravity --agent antigravity --data-dir {data_dir}"
    return server, {"PreInvocation": [{"type": "command", "command": command, "timeout": 10}]}


def _antigravity_files(home: Path) -> tuple[dict, dict]:
    return json.loads(_read(home / "mcp_config.json") or "{}"), json.loads(_read(home / "hooks.json") or "{}")


def antigravity_status(data_dir: Path, home: Path) -> dict:
    """Our server and hook in Antigravity's files: installed, differs or missing (read only)."""
    (server, hook), (config, hooks) = antigravity_entries(data_dir), _antigravity_files(home)

    def state(held, ours) -> str:
        return "missing" if held is None else "installed" if held == ours else "differs"
    return {"home": str(home), "mcp_server": state(config.get("mcpServers", {}).get(SERVER), server),
            "hook": state(hooks.get(ANTIGRAVITY_HOOK), hook)}


def install_antigravity(data_dir: Path, home: Path) -> dict:
    (server, hook), (config, hooks) = antigravity_entries(data_dir), _antigravity_files(home)
    config.setdefault("mcpServers", {})[SERVER] = server
    hooks[ANTIGRAVITY_HOOK] = hook
    _write(home / "mcp_config.json", json.dumps(config, indent=2) + "\n")
    _write(home / "hooks.json", json.dumps(hooks, indent=2) + "\n")
    _remember(data_dir, "antigravity", home)
    return {**antigravity_status(data_dir, home),
            "next": "Restart Antigravity once; a later version of this program needs no restart.",
            "approvals": "Antigravity asks by no form and does not say its permission mode: a rewrite or deletion is "
                         "asked about in this program's own dialog, unless approvals.unasked_agents in memory.toml "
                         "lists antigravity."}


def remove_antigravity(data_dir: Path, home: Path) -> dict:
    config, hooks = _antigravity_files(home)
    if config.get("mcpServers", {}).pop(SERVER, None) is not None:
        _write(home / "mcp_config.json", json.dumps(config, indent=2) + "\n")
    if hooks.pop(ANTIGRAVITY_HOOK, None) is not None:
        _write(home / "hooks.json", json.dumps(hooks, indent=2) + "\n")
    _remember(data_dir, "antigravity", None)
    return {"home": str(home), "mcp_server": "missing", "hook": "missing", "next": "Restart Antigravity."}


# -- every agent found ------------------------------------------------------------------------------------------

def claude_home(data_dir: Path, given: Path | None = None) -> Path:
    return Path(given or os.environ.get("CLAUDE_CONFIG_DIR") or installed(data_dir).get("claude-code")
                or Path.home() / ".claude").expanduser().resolve()


def _claude_settings(home: Path) -> dict:
    path = home / "settings.json"
    try:
        obj = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
        if not isinstance(obj, dict) or not isinstance(obj.get("hooks", {}), dict):
            raise ValueError("expected an object with an optional hooks object")
        for event in _CLAUDE_EVENTS:
            groups = obj.get("hooks", {}).get(event, [])
            if not isinstance(groups, list) or not all(isinstance(g, dict) and isinstance(g.get("hooks"), list)
                                                       for g in groups):
                raise ValueError(f"hooks.{event} must contain hook groups")
        return obj
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}; not modifying settings") from exc


_CLAUDE_EVENTS = {"UserPromptSubmit": 15, "PreToolUse": 15, "PostToolUse": 8}


def _claude_group(data_dir, event):
    command = shlex.join([Path(sys.executable).as_posix(), "-m", CODEX_HOOK, "--agent", "claude-code",
                          "--data-dir", Path(data_dir).resolve().as_posix()])
    matcher = {"PostToolUse": "*", "PreToolUse": f"^mcp__{SERVER}__fact_store$"}.get(event)
    return {**({"matcher": matcher} if matcher else {}),
            "hooks": [{"type": "command", "command": command, "timeout": _CLAUDE_EVENTS[event]}]}


def _claude_owned(entry):
    if not isinstance(entry, dict) or entry.get("type") != "command" or not isinstance(entry.get("command"), str):
        return False
    try:
        words = shlex.split(entry["command"])
    except ValueError:
        return False
    return len(words) == 7 and words[1:6] == ["-m", CODEX_HOOK, "--agent", "claude-code", "--data-dir"]


def claude_code_status(data_dir: Path, home: Path) -> dict:
    obj = _claude_settings(home)
    result = {}
    for event in _CLAUDE_EVENTS:
        expected = _claude_group(data_dir, event)
        matches = [{**g, "hooks": [h]} for g in obj.get("hooks", {}).get(event, []) for h in g["hooks"]
                   if _claude_owned(h)]
        result[event] = "installed" if matches == [expected] else "differs" if matches else "missing"
    return {"settings": str(home / "settings.json"), "events": result,
            "disabled": obj.get("disableAllHooks") is True}


def _set_claude(data_dir, home, add):
    original = _claude_settings(home)
    obj = dict(original)
    hooks = dict(obj.get("hooks", {}))
    for event in _CLAUDE_EVENTS:
        if not add and not any(_claude_owned(h) for g in hooks.get(event, []) for h in g["hooks"]):
            continue
        kept = []
        for group in hooks.get(event, []):
            rest = [h for h in group["hooks"] if not _claude_owned(h)]
            if rest or not group["hooks"]:
                kept.append({**group, "hooks": rest})
        if add:
            kept.append(_claude_group(data_dir, event))
        if kept:
            hooks[event] = kept
        else:
            hooks.pop(event, None)
    if hooks:
        obj["hooks"] = hooks
    elif original.get("hooks"):
        obj.pop("hooks", None)
    if obj != original:
        if _claude_settings(home) != original:
            raise ValueError(f"{home / 'settings.json'} changed while installing/removing hooks; retry")
        _write(home / "settings.json", json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    _remember(data_dir, "claude-code", home if add else None)
    return claude_code_status(data_dir, home)


def install_claude_code(data_dir: Path, home: Path) -> dict:
    status = _set_claude(data_dir, home, True)
    mcp = shlex.join(["claude", "mcp", "add", "--scope", "user", SERVER, "--", Path(sys.executable).as_posix(),
                      "-m", "agents_memory_ledger.adapters.mcp", "--agent", "claude-code", "--data-dir",
                      Path(data_dir).resolve().as_posix()])
    return {**status, "next": ("disableAllHooks is true; enable hooks in Claude Code first. " if status["disabled"] else "")
            + f"Restart Claude Code. For on-demand tools, run in the same Claude profile (Bash): {mcp}"}


def remove_claude_code(data_dir: Path, home: Path) -> dict:
    return _set_claude(data_dir, home, False)


FOUND = ("codex", "hermes", "opencode", "dsh", "zcode", "claude-code")


def found(agent: str, home: Path) -> bool:
    """Whether *agent*'s settings are here: its directory, or for ZCode the .zcode directory its config is in (the
    user's own, or the workspace's it was installed into)."""
    if agent == "zcode":
        return any(parent.name == ".zcode" and parent.is_dir() for parent in Path(home).parents)
    return Path(home).is_dir()


def guarded(step, data_dir: Path, home: Path) -> dict:
    """step(data_dir, home), or {"error": ...} when that agent's settings cannot be read or written: one agent's
    broken file must not stop the others from being set up or listed."""
    try:
        return step(data_dir, home)
    except (OSError, ValueError) as exc:  # JSON and TOML decode errors are ValueErrors
        return {"error": str(exc)}


def install_found(data_dir: Path, homes: dict) -> dict:
    """Each agent of FOUND whose settings are here, installed (which also repairs); the others "not found". What is
    left for a person (a file of the agent's own to edit, a restart, the trust of a hook) is each one's "next"."""
    installers = {"codex": install_codex, "hermes": install_hermes, "opencode": install_opencode, "dsh": install_dsh,
                  "zcode": install_zcode, "claude-code": install_claude_code}
    return {agent: guarded(installers[agent], data_dir, homes[agent]) if found(agent, homes[agent]) else "not found"
            for agent in FOUND}


def own_memory(agent: str, home: Path) -> str | None:
    """How to turn off *agent*'s own memory while it is on beside this one (the model then has two places to keep a
    fact and may use either), or None. Codex: its memories feature, off unless turned on. Hermes: MEMORY.md and
    USER.md, on beside any memory provider until both are turned off. Read only."""
    if agent == "codex":
        try:
            features = tomllib.loads(_read(Path(home) / "config.toml")).get("features", {})
        except tomllib.TOMLDecodeError:
            return None
        return f"set memories = false under [features] in {Path(home) / 'config.toml'}" \
            if features.get("memories") is True else None
    if agent == "hermes":
        text = _read(Path(home) / "config.yaml").replace("\r\n", "\n")
        on = [key for key in ("memory_enabled", "user_profile_enabled")
              if not re.search(rf"(?mi)^memory:[ \t]*\n(?:[ \t]+.*\n)*?[ \t]+{key}:[ \t]*(false|no|off)\b", text)]
        commands = " and ".join(f"hermes config set memory.{key} false" for key in on)
        return (f"move what MEMORY.md and USER.md hold into the shared memory, then with HERMES_HOME set to {home}, "
                f"run {commands}") if on else None
    return None
