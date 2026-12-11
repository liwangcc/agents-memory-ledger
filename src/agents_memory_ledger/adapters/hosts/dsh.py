"""DeepSeek Harness (dsh): its plugin's copy, and the lines for its cordis.patch.yml, which is never written
here."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from .common import PLUGIN, SERVER, read, remember


DSH_PATCH = "dsh-cordis-patch.yml"  # in the data directory: the lines for a cordis.patch.yml, which is never written
_DSH_SOURCE = Path(__file__).resolve().parent.parent / "dsh_plugin"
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
        return json.loads(read(target / "package.json")).get("name") == f"{PLUGIN}-dsh"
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
        text = read(path)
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
    remember(data_dir, "dsh", home)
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
    remember(data_dir, "dsh", None)
    status = dsh_status(data_dir, home)
    if status["patch_file"]:
        status["next"] = f"take the {PLUGIN} entries out of {status['patch_file']}, then restart dsh"
    return status
