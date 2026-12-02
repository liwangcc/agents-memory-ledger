"""Generate src/agents_memory_ledger/engine/holographic from the upstream Holographic plugin, when upstream changes.

    python tools/sync_engine.py [--holographic DIR]

That part of the engine is the plugin's own code, so the store, recall, history and the write gate behave as they
do under Hermes. Only the lines that import from Hermes change: they import the same names from agents_memory_ledger.host.
The run fails when the source imports something from Hermes that host.py does not answer. Never edit
engine/holographic: change the source (or host.py) and run this again.

engine/semantic is this package's own code. It began as the daily Hermes setup's holographic-semantic plugin
(0.6.1, 2026-12-01) and is edited here since; this tool leaves it alone. Its imports from Hermes still go through
host.py, and tests/unit/test_core.py checks both parts for any that does not."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
ENGINE = PROJECT / "src" / "agents_memory_ledger" / "engine"
HOST = PROJECT / "src" / "agents_memory_ledger" / "host.py"

# Top-level names of Hermes' modules as the plugins import them.
HERMES = {"agent", "hermes_cli", "hermes_constants", "hermes_state_wal", "hermes_time", "hermes_yaml", "plugins",
          "sqlite_support", "tools", "utils"}
_IMPORT = re.compile(rf"^([ \t]*)from (?:{'|'.join(sorted(HERMES))})(?:\.[\w.]+)? import ", re.M)
# The Desktop panel's field declarations: Hermes' web server loads them by path, the engine never imports them.
SKIP = {"config_schema.py"}
# (package, extra files and directories the code reads at run time or that its licence requires)
EXTRAS = {"holographic": ("dictionaries", "LICENSE", "LICENSES")}


def host_names() -> set[str]:
    tree = ast.parse(HOST.read_text(encoding="utf-8"))
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for target in node.targets for t in ast.walk(target) if isinstance(t, ast.Name))
    return names


def check(path: Path, text: str, answered: set[str]) -> list[str]:
    """What still ties this file to Hermes after the rewrite."""
    problems = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            modules = [node.module]
            if node.module == "agents_memory_ledger.host":
                problems += [f"{path.name}:{node.lineno} host.py has no {alias.name}"
                             for alias in node.names if alias.name not in answered]
        else:
            continue
        problems += [f"{path.name}:{node.lineno} imports {module} from Hermes"
                     for module in modules if module.split(".")[0] in HERMES]
    return problems


def revision(source: Path) -> dict:
    """The commit a source directory is at, when it is the root of its own checkout (the upstream plugin)."""
    def git(*args: str) -> str:
        done = subprocess.run(["git", "-C", str(source), *args], capture_output=True, text=True, check=False)
        return done.stdout.rstrip() if done.returncode == 0 else ""  # a status line starts with a space

    if not git("rev-parse", "--show-toplevel") or Path(git("rev-parse", "--show-toplevel")) != source.resolve():
        return {}
    changed = sorted(line[3:] for line in git("status", "--porcelain").splitlines())
    return {"commit": git("rev-parse", "HEAD"), "changed_since_commit": changed}


def copy(package: str, source: Path, answered: set[str]) -> tuple[dict, list[str]]:
    target = ENGINE / package
    target.mkdir(parents=True)
    files, problems = {}, []
    for path in sorted(source.glob("*.py")):
        if path.name in SKIP:
            continue
        raw = path.read_bytes()
        text = _IMPORT.sub(r"\1from agents_memory_ledger.host import ", raw.decode("utf-8"))
        problems += check(path, text, answered)
        (target / path.name).write_bytes(text.encode("utf-8"))
        files[path.name] = hashlib.sha256(raw).hexdigest()
    for name in EXTRAS[package]:
        extra = source / name
        if extra.is_dir():
            shutil.copytree(extra, target / name, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(extra, target / name)
    version = re.search(r"^version:\s*(\S+)", (source / "plugin.yaml").read_text(encoding="utf-8"), re.M)
    return {"version": version.group(1) if version else "", **revision(source), "sha256": files}, problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--holographic", type=Path, required=True,
                        help="an upstream Holographic checkout with patches/holographic-76689f9-agents-memory-ledger.patch "
                             "applied (patches/README.md)")
    options = parser.parse_args()
    answered = host_names()
    if (ENGINE / "holographic").exists():
        shutil.rmtree(ENGINE / "holographic")
    record = json.loads((ENGINE / "SOURCE.json").read_text(encoding="utf-8"))  # engine/semantic's entry stays
    record["holographic"], problems = copy("holographic", options.holographic.resolve(strict=True), answered)
    (ENGINE / "SOURCE.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    for problem in problems:
        print(problem, file=sys.stderr)
    print(f"engine: holographic {record['holographic']['version']}, {len(record['holographic']['sha256'])} modules, "
          f"{len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
