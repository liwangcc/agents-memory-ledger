"""The suite runs with Hermes unimportable, whatever the interpreter has installed, on synthetic facts in
temporary directories, and never reaches the port a daily semantic sidecar listens on."""
from pathlib import Path
import socket
import sys

import pytest

HERMES = {"agent", "hermes_cli", "hermes_constants", "hermes_state_wal", "hermes_time", "hermes_yaml", "plugins",
          "sqlite_support", "tools", "utils"}


class _NoHermes:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if name.split(".")[0] in HERMES:
            raise ImportError(f"{name} is a Hermes module: the memory core must not import it")
        return None


sys.meta_path.insert(0, _NoHermes)

from agents_memory_ledger.core import Memory  # noqa: E402

FACTS = [
    ("The red umbrella is beside the garden gate.", ["umbrella"]),
    ("The copper telescope is in the cedar cabinet.", ["telescope"]),
    ("周五的例会改到下午三点，在二楼会议室。", ["例会"]),
]


# These replay a training run against the development set kept on the training machine (ignored by git) and
# the byte hashes locked there, so a fresh clone skips them.
_JDEV = Path(__file__).resolve().parents[1] / "benchmarks/results/scenario-v1/b1/jdev.json"
_LOCAL = {"test_replay_live_matrix_on_both_axes", "test_grouped_folds_and_reference",
          "test_budget_never_calls_lost_coverage_a_quiet_match", "test_local_runner_does_not_rebind_the_official_run",
          "test_changed_profile_is_rejected", "test_seed_and_lock_preflight",
          "test_sealed_keyword_training_and_fixture_sources"}


def pytest_collection_modifyitems(items):
    if not _JDEV.exists():
        for item in items:
            if item.originalname in _LOCAL:
                item.add_marker(pytest.mark.skip(reason="needs the training machine's benchmarks/results"))


@pytest.fixture(autouse=True)
def no_daily_sidecar(monkeypatch):
    """127.0.0.1:8791 is the engine's default sidecar address, and where a daily setup's sidecar listens. A test
    that asks for semantic recall names another port; one that reaches this one fails, whatever the engine made
    of the refusal. (The services the tests start are separate processes: their settings name their own ports.)"""
    reached = []

    def guarded(method):
        def connect(self, address, *rest):
            if isinstance(address, tuple) and address[1:2] == (8791,):
                reached.append(address)
                raise ConnectionRefusedError("port 8791 is not for tests")
            return method(self, address, *rest)
        return connect

    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, guarded(getattr(socket.socket, name)))
    yield
    assert not reached, f"a test tried to reach the daily sidecar's port: {reached}"


def title(text) -> str:
    """A title for a synthetic fact: its opening words, as a new fact must have one."""
    return " ".join(text.split()[:3]).strip(" .,:;，。")[:40]


def add(memory, text, keywords=None):
    out = memory.call("fact_store", {"action": "add", "content": text, "origin": "said", "title": title(text),
                                     **({"keywords": keywords} if keywords else {})})
    assert out.get("status") == "added", out
    return out["fact_id"]


def versions(memory, *facts) -> dict:
    """expect for a write to these facts, as a writer that read them just now gives it: {"<fact_id>": <version_id>}."""
    return {str(fact): version for fact, version in memory._versions(facts).items()}


@pytest.fixture
def memory(tmp_path):
    memory = Memory(tmp_path / "data")
    memory.ids = [add(memory, text, keywords) for text, keywords in FACTS]
    yield memory
    memory.close()
