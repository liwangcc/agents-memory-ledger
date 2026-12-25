"""Claude Code: the before-turn, before-tool, after-tool, end-of-turn and after-compaction hooks in its settings.json;
its MCP server is registered by the person (the install's next step says how)."""
from __future__ import annotations

import json
import os
import shlex
import sys
from pathlib import Path

from .common import CODEX_HOOK, SERVER, installed, remember, write


_CLAUDE_EVENTS = {"UserPromptSubmit": 15, "PreToolUse": 15, "PostToolUse": 8, "Stop": 8, "SessionStart": 8}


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


def _claude_group(data_dir, event):
    command = shlex.join([Path(sys.executable).as_posix(), "-m", CODEX_HOOK, "--agent", "claude-code",
                          "--data-dir", Path(data_dir).resolve().as_posix()])
    matcher = {"PostToolUse": "*", "PreToolUse": f"^mcp__{SERVER}__fact_store$", "SessionStart": "compact"}.get(event)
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
        write(home / "settings.json", json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    remember(data_dir, "claude-code", home if add else None)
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
