"""OpenCode 2: the plugin in its plugins directory, which registers its own MCP server; opencode.json is never
written."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from .common import PLUGIN, SERVER, read, remember


_OPENCODE_SOURCE = Path(__file__).resolve().parent.parent / "opencode_plugin"


def opencode_home(given: Path | None = None) -> Path:
    """OpenCode's global configuration directory: XDG_CONFIG_HOME/opencode, else ~/.config/opencode, Windows too."""
    base = os.environ.get("XDG_CONFIG_HOME")
    return Path(given or (Path(base) / "opencode" if base else Path.home() / ".config" / "opencode")).expanduser()


def _opencode_files(data_dir: Path) -> dict[str, bytes]:
    """The plugin directory as it should be: the plugin, and where the service and the MCP server's Python are."""
    files = {name: (_OPENCODE_SOURCE / name).read_bytes() for name in ("server.js", "package.json")}
    where = {"data_dir": str(data_dir), "python": sys.executable}
    files["settings.json"] = (json.dumps(where, indent=2) + "\n").encode("utf-8")
    return files


def _ours_opencode(target: Path) -> bool:
    try:
        return json.loads(read(target / "package.json")).get("name") == f"{PLUGIN}-opencode"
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
    remember(data_dir, "opencode", home)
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
    remember(data_dir, "opencode", None)
    return opencode_status(data_dir, home)
