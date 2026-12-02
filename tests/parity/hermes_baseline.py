"""Play scenario.py against the plugins as Hermes loads them, in a temporary profile with synthetic facts.

    <hermes python> hermes_baseline.py CORE_CHECKOUT PATCHED_HOLOGRAPHIC SEMANTIC_PLUGIN [--write]

Compares the transcript with hermes_transcript.json (exit 1 on a difference); --write records it instead. The
standalone side of the comparison is test_parity.py."""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "hermes_transcript.json"


def transcript(core: Path, base: Path, plugin: Path) -> list:
    sys.path[:0] = [str(core), str(HERE)]
    import scenario

    with tempfile.TemporaryDirectory(prefix="agents-memory-ledger-parity-") as tmp:
        home = Path(tmp)
        ignore = shutil.ignore_patterns(".git", "__pycache__", "tests", "docs", "results", "diagram")
        shutil.copytree(base, home / "plugins" / "holographic", ignore=ignore)
        shutil.copytree(plugin, home / "plugins" / "holographic-semantic", ignore=ignore)
        (home / "config.yaml").write_text("memory:\n  provider: holographic-semantic\n", encoding="utf-8")
        os.environ["HERMES_HOME"] = str(home)
        from plugins.memory import load_memory_provider

        provider = load_memory_provider("holographic-semantic", register_skills=False)
        provider.initialize("parity", hermes_home=str(home))
        try:
            return scenario.run(provider)
        finally:
            provider.shutdown()


if __name__ == "__main__":
    write = "--write" in sys.argv
    played = transcript(*(Path(arg).resolve(strict=True) for arg in sys.argv[1:] if arg != "--write"))
    text = json.dumps(played, ensure_ascii=False, indent=1) + "\n"
    if write:
        GOLDEN.write_text(text, encoding="utf-8")
        print(f"wrote {GOLDEN.name}: {len(played)} steps")
    elif text != GOLDEN.read_text(encoding="utf-8"):
        recorded = json.loads(GOLDEN.read_text(encoding="utf-8"))
        differing = [i for i, (a, b) in enumerate(zip(played, recorded)) if a != b]
        print(f"DIFFERENT from {GOLDEN.name}: steps {differing or 'count'}", file=sys.stderr)
        sys.exit(1)
    else:
        print(f"SAME as {GOLDEN.name}: {len(played)} steps")
