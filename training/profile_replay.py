"""Verify current profile-aware code against a separate, pinned replay registration.

Original receipts, scores and training data stay byte-identical. Only paths in this
registration have a successor. Never use a current hash to populate a historic field.
"""
from pathlib import Path
from scenario_keywords import ROOT, SPEC, load, require
from task_recall import sha
from v4_data import file_sha

REGISTRATION = SPEC / "profile-replay-20261218.json"
REPLAY_SHA = "723a9fd360da67e09c6a1f4bd322f9501b391e768cf22b0f1511d6a81bf5de55"
RULE = "src/agents_memory_ledger/engine/semantic/judged_recall.py"


def verified():
    require(file_sha(REGISTRATION) == REPLAY_SHA, "profile replay registration changed")
    link = load(REGISTRATION)
    for group in ("sources", "current"):
        for name, digest in link[group].items():
            require(file_sha(ROOT / name) == digest, f"profile replay drift: {name}")
    code = (ROOT / RULE).read_bytes()
    require(sha(code[code.index(b"def two_hop_tokens("):]) == link["two_hop_definition_sha256"],
            "two-hop implementation changed")
    return link


def current_files(recorded):
    """Translate only the reviewed hashes. Unlisted inputs still require exact equality."""
    link = verified()
    result = dict(recorded)
    for name in recorded.keys() & link["original"].keys():
        require(recorded[name] in (link["original"][name], link["current"][name]),
                f"unknown profile replay origin: {name}")
        result[name] = link["current"][name]
    return result


def matches(path, recorded):
    path = Path(path).resolve()
    name = path.relative_to(ROOT).as_posix()
    return current_files({name: recorded})[name] == file_sha(path)
