"""Registering the adapters with their agents and taking them out again, one module per host (adapters/hosts/):
Codex, Hermes, OpenCode, ZCode, DeepSeek Harness, Claude Code and Antigravity. Installing twice changes nothing the
second time, so it also repairs a registration another tool overwrote. Everything else in an agent's settings is left
as it is; Hermes' config.yaml, OpenCode's opencode.json and dsh's cordis.patch.yml are never written.

Here: each host's install, status and remove under one name for the command line, setup and the doctor
(install_<agent>, <agent>_status, remove_<agent>), and installing for every host whose settings are on this machine."""
from __future__ import annotations

from pathlib import Path

from .hosts import codex, hermes
from .hosts.antigravity import (antigravity_entries, antigravity_home, antigravity_status, install_antigravity,
                                remove_antigravity)
from .hosts.claude_code import claude_code_status, claude_home, install_claude_code, remove_claude_code
from .hosts.codex import (AFTER_TOOL, BEFORE_TOOL, HOOK, codex_home, codex_hooks, codex_hooks_lost, codex_status, install_codex,
                          remove_bridge, remove_codex)
from .hosts.common import PLUGIN, SERVER, installed, why
from .hosts.dsh import DSH_PATCH, dsh_home, dsh_status, install_dsh, remove_dsh
from .hosts.hermes import (SNIPPET, hermes_copy_step, hermes_home, hermes_provider_step, hermes_snippet, hermes_status,
                           hermes_steps, install_hermes, remove_hermes)
from .hosts.opencode import install_opencode, opencode_home, opencode_status, remove_opencode
from .hosts.zcode import _zcode_hook, install_zcode, remove_zcode, zcode_config, zcode_hook_check, zcode_status

__all__ = [
    "AFTER_TOOL", "BEFORE_TOOL", "DSH_PATCH", "FOUND", "HOOK", "PLUGIN", "SERVER", "SNIPPET", "_zcode_hook",
    "antigravity_entries", "antigravity_home", "antigravity_status", "claude_code_status", "claude_home",
    "codex_home", "codex_hooks", "codex_hooks_lost", "codex_status", "dsh_home", "dsh_status", "found", "guarded", "hermes_copy_step",
    "hermes_home", "hermes_provider_step", "hermes_snippet", "hermes_status", "hermes_steps", "install_antigravity",
    "install_claude_code", "install_codex", "install_dsh", "install_found", "install_hermes", "install_opencode",
    "install_zcode", "installed", "opencode_home", "opencode_status", "own_memory", "remove_antigravity",
    "remove_bridge", "remove_claude_code", "remove_codex", "remove_dsh", "remove_hermes", "remove_opencode",
    "remove_zcode", "zcode_config", "zcode_hook_check", "zcode_status"]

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
    except (OSError, ValueError, RuntimeError, AttributeError, TypeError) as exc:  # JSON and TOML decode errors are
        # ValueErrors; the last two come of a file that is laid out otherwise
        return {"error": why(exc)}


def install_found(data_dir: Path, homes: dict) -> dict:
    """Each agent of FOUND whose settings are here, installed (which also repairs); the others "not found". What is
    left for a person (a file of the agent's own to edit, a restart, the trust of a hook) is each one's "next"."""
    installers = {"codex": install_codex, "hermes": install_hermes, "opencode": install_opencode, "dsh": install_dsh,
                  "zcode": install_zcode, "claude-code": install_claude_code}
    return {agent: guarded(installers[agent], data_dir, homes[agent]) if found(agent, homes[agent]) else "not found"
            for agent in FOUND}


def own_memory(agent: str, home: Path) -> str | None:
    """How to turn off *agent*'s own memory while it is on beside this one (the model then has two places to keep a
    fact and may use either), or None: Codex's and Hermes' are read (hosts/codex.py, hosts/hermes.py)."""
    asked = {"codex": codex.own_memory, "hermes": hermes.own_memory}.get(agent)
    return asked(home) if asked else None
