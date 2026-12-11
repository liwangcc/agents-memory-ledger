"""ZCode: its recall, permission and fact-update process hooks in its config.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .common import CODEX_HOOK, SERVER, installed, read, remember, write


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
    settings = json.loads(read(config) or "{}")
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
    settings = json.loads(read(config) or "{}")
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
    write(config, json.dumps(settings, indent=2, ensure_ascii=False) + "\n")


def install_zcode(data_dir: Path, config: Path) -> dict:
    _set_zcode(config, data_dir)
    remember(data_dir, "zcode", config)
    return {**zcode_status(data_dir, config), "next": "Trust the hooks in ZCode if this is a workspace config, then "
            "start a new task or use /reload. The MCP server for memory tools is configured separately."}


def remove_zcode(data_dir: Path, config: Path) -> dict:
    _set_zcode(config, None)
    if installed(data_dir).get("zcode") == str(config):
        remember(data_dir, "zcode", None)
    return zcode_status(data_dir, config)
