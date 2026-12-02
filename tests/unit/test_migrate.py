"""Migrating a store into a data directory: the source untouched, the rows the same, the settings carried over,
and nothing left behind when it cannot be done. The source here is made with the same engine, in another place."""
import json

import pytest

from agents_memory_ledger import backup, migrate
from agents_memory_ledger import config as settings
from agents_memory_ledger.__main__ import main
from agents_memory_ledger.core import Memory
from conftest import FACTS, add, versions

HERMES_CONFIG = """model:
  default: some-model
plugins:
  disabled: []
  other-plugin:
    semantic_enabled: false
  hermes-memory-store:
    db_path: $HERMES_HOME/memory_store.db   # the profile's own
    semantic_enabled: true
    semantic_url: http://127.0.0.1:9   # no test may reach 8791, the default
    semantic_tau: 0.58
    semantic_judge: "true"
    semantic_judge_model: 'D:\\models\\qwen3-reranker'
    catalog_enabled: true
    catalog_max_tokens: 3000
    prefetch_repeat_turns: 4
    min_trust_threshold: 0.35
    embedding_headers:
      X-Thing: value
memory:
  provider: holographic-semantic
"""


@pytest.fixture
def profile(tmp_path):
    """A stand-in for a Hermes profile: its store, written by the engine, and its config.yaml."""
    home = tmp_path / "hermes"
    memory = Memory(home)
    ids = [add(memory, text, keywords) for text, keywords in FACTS]
    change = {"action": "change", "fact_id": ids[0], "content": "The red umbrella is in the hallway.",
              "expect": versions(memory, ids[0])}
    assert memory.call("fact_store", change, memory.preview("fact_store", change))["status"] == "changed"
    memory.close()
    (home / "config.yaml").write_text(HERMES_CONFIG, encoding="utf-8")
    return home


def test_the_settings_of_a_hermes_profile(profile):
    found = migrate.from_hermes(profile)
    assert found["database"] == profile / "memory_store.db"
    assert found["updates"] == {
        "models.embedding.mode": "local", "models.embedding.url": "http://127.0.0.1:9",
        "models.reranker.enabled": True, "models.reranker.model": "D:\\models\\qwen3-reranker",
        "recall.repeat_turns": 4, "recall.min_trust": 0.35, "engine.semantic_tau": 0.58}
    assert [note.split(" ")[0] for note in found["skipped"]] == ["embedding_headers", "catalog_enabled",
                                                                 "catalog_max_tokens"]  # the catalog starts off
    (profile / "config.yaml").write_text("plugins:\n  hermes-memory-store:\n    scope: user\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="per user"):
        migrate.from_hermes(profile)


def test_migrate_from_a_hermes_profile(profile, tmp_path, capsys):
    source = profile / "memory_store.db"
    before, bytes_before = backup.stats(source), source.read_bytes()
    data = tmp_path / "data"
    assert main(["migrate", "--from-hermes", str(profile), "--data-dir", str(data)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert source.read_bytes() == bytes_before  # the source was only read
    assert report["tables_after"]["facts"] == before["tables"]["facts"] == len(FACTS)
    assert report["tables_after"]["fact_versions"] == before["tables"]["fact_versions"]
    assert backup.stats(data / "memory_store.db")["tables"]["facts"] == len(FACTS)
    assert json.loads((data / "migration-report.json").read_text(encoding="utf-8"))["source"] == str(source)
    assert backup.stats(report["backup"])["tables"] == before["tables"]

    config = settings.load(data, {})
    assert not config.warnings and config.values["recall"]["repeat_turns"] == 4
    assert config.values["models"]["reranker"]["model"] == "D:\\models\\qwen3-reranker"
    assert config.values["engine"] == {"semantic_tau": 0.58}
    assert "models.embedding.mode" in report["settings_written"]

    assert main(["recall", "Where is the red umbrella now, in the hallway?", "--direct", "--data-dir", str(data)]) == 0
    assert "hallway" in json.loads(capsys.readouterr().out)["context"]
    assert main(["migrate", str(source), "--data-dir", str(data)]) == 1  # this directory already has a store
    assert "already exists" in capsys.readouterr().err


def test_a_migration_that_cannot_be_checked_leaves_no_store(profile, tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setattr(Memory, "__init__", lambda self, *args, **kwargs: (_ for _ in ()).throw(RuntimeError("engine")))
    with pytest.raises(RuntimeError, match="engine"):
        migrate.migrate(profile / "memory_store.db", data, updates={"recall.repeat_turns": 4})
    assert not (data / "memory_store.db").exists() and not (data / "memory.toml").exists()
    assert list((data / "backups").glob("*.db"))  # the copy of the source stays: it is the user's backup


def test_settings_that_cannot_be_honoured_stop_the_migration_first(profile, tmp_path):
    with pytest.raises(settings.ConfigError):
        migrate.migrate(profile / "memory_store.db", tmp_path / "data", updates={"recall.repeat_turns": "many"})
    assert not (tmp_path / "data" / "backups").exists()


def test_the_report_on_disk_says_what_was_not_carried_over(profile, tmp_path, capsys):
    data = tmp_path / "data"
    assert main(["migrate", "--from-hermes", str(profile), "--data-dir", str(data)]) == 0
    printed = json.loads(capsys.readouterr().out)
    on_disk = json.loads((data / "migration-report.json").read_text(encoding="utf-8"))
    assert on_disk == printed
    assert [note.split(" ")[0] for note in on_disk["settings_skipped"]] == [
        "embedding_headers", "catalog_enabled", "catalog_max_tokens"]


def test_the_wait_for_the_sidecar_comes_along_unless_it_is_too_long(tmp_path):
    for written, carried in ((800, True), (9000, False)):  # recall may wait 7000 ms at most
        home = tmp_path / f"profile-{written}"
        home.mkdir()
        (home / "config.yaml").write_text(
            f"plugins:\n  hermes-memory-store:\n    semantic_timeout_ms: {written}\n    semantic_tau: 0.6\n",
            encoding="utf-8")
        found = migrate.from_hermes(home)
        assert found["updates"].get("recall.semantic_timeout_ms") == (written if carried else None), found
        assert found["updates"]["engine.semantic_tau"] == 0.6  # the rest is carried either way
        assert [note.split(" ")[0] for note in found["skipped"]] == ([] if carried else ["semantic_timeout_ms"])
        assert carried or "7000" in found["skipped"][0]
