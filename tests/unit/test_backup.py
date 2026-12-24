"""stats, backup and restore of a store file: read-only on the source, no fact text in the counts."""
from contextlib import closing
import json
import sqlite3

import pytest

from agents_memory_ledger import backup, config, host
from agents_memory_ledger.__main__ import main
from agents_memory_ledger.core import Memory
from conftest import FACTS, versions


def test_backup_and_restore(memory, tmp_path, capsys):
    database = memory.data_dir / "memory_store.db"
    before = backup.stats(database)  # while the service has the store open
    assert before["tables"]["facts"] == len(FACTS) and before["tables"]["fact_versions"] >= len(FACTS)
    assert "umbrella" not in json.dumps(before)

    report = backup.backup(database, tmp_path / "backups", export_json=True)
    assert report["stats"]["tables"] == before["tables"]
    exported = json.loads(open(report["export"], encoding="utf-8").read())
    assert {row["content"] for row in exported["facts"]} == {text for text, _ in FACTS}

    forget = {"action": "forget_many", "fact_ids": memory.ids[:2], "expect": versions(memory, *memory.ids[:2])}
    assert memory.call("fact_store", forget, memory.preview("fact_store", forget))["forgotten"]
    memory.close()
    assert backup.stats(database)["tables"]["facts"] == 1

    assert main(["restore", report["backup"], str(database)]) == 0
    assert json.loads(capsys.readouterr().out)["stats"]["tables"] == before["tables"]
    restored = Memory(memory.data_dir)
    try:
        found = restored.call("fact_store", {"action": "search", "query": "red umbrella"})
        assert [f["fact_id"] for f in found["results"]] == memory.ids[:1]
    finally:
        restored.close()


def test_cli_reports_failure_in_the_exit_code(tmp_path, capsys):
    assert main(["stats", str(tmp_path / "missing.db")]) == 1
    assert "error" in json.loads(capsys.readouterr().err)


def test_cli_recall(memory, capsys):
    memory.close()
    assert main(["recall", "Where is the red umbrella beside the garden gate?",
                 "--direct", "--data-dir", str(memory.data_dir)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["fact_ids"] == memory.ids[:1] and "seconds" in out


def test_restore_over_a_file_sqlite_cannot_read(memory, tmp_path, capsys):
    from agents_memory_ledger import doctor

    database = memory.data_dir / "memory_store.db"
    report = backup.backup(database, tmp_path / "backups")
    memory.close()
    database.write_bytes(b"this is not a database")
    assert backup.unreadable(database) and not backup.unreadable(tmp_path / "missing.db")

    homes = (tmp_path / "no-codex", tmp_path / "no-hermes")
    found = doctor.examine(memory.data_dir, *homes)  # it says what is wrong and what to run, and does not fall over
    damage = [f for f in found["findings"] if f["check"] == "store"]
    assert not found["ok"] and damage[0]["level"] == "error" and "agents-memory-ledger restore" in damage[0]["fix"]

    assert main(["restore", report["backup"], str(database)]) == 0
    restored = json.loads(capsys.readouterr().out)
    assert restored["stats"]["tables"]["facts"] == len(FACTS)
    assert open(restored["set_aside"], "rb").read() == b"this is not a database"  # kept, under another name
    assert doctor.examine(memory.data_dir, *homes)["ok"]


def older_store(data):
    """A store as the engine's first releases left it: no history, no meta table."""
    data.mkdir(parents=True)
    database = data / "memory_store.db"
    with closing(sqlite3.connect(database)) as conn:
        conn.executescript("CREATE TABLE facts (fact_id INTEGER PRIMARY KEY AUTOINCREMENT, content TEXT NOT NULL UNIQUE, "
                           "category TEXT DEFAULT 'general', tags TEXT DEFAULT '', trust_score REAL DEFAULT 0.5, "
                           "retrieval_count INTEGER DEFAULT 0, helpful_count INTEGER DEFAULT 0, "
                           "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
        conn.executemany("INSERT INTO facts (content) VALUES (?)", [(text,) for text, _ in FACTS])
        conn.commit()
    return database


def started(data, environ=None):
    from agents_memory_ledger.service import Service

    Service(config.load(data, environ or {})).close()
    return sorted((data / "backups").glob("*.pre-upgrade-*.db"))


def test_the_service_copies_an_older_store_before_the_engine_changes_its_layout(tmp_path):
    database = older_store(tmp_path / "data")
    (copy,) = started(tmp_path / "data")
    assert backup.stats(copy)["tables"] == {"facts": len(FACTS)}  # as it was
    now = backup.stats(database)["tables"]
    assert now["facts"] == len(FACTS) and now["fact_versions"] >= len(FACTS) and "meta" in now
    assert started(tmp_path / "data") == [copy]  # brought up to this version: nothing changes any more


def test_no_copy_when_it_is_turned_off_or_there_is_nothing_to_lose(tmp_path):
    older_store(tmp_path / "off")
    assert started(tmp_path / "off", {"AGENTS_MEMORY_LEDGER__STORAGE__BACKUP_BEFORE_MIGRATION": "false"}) == []
    assert started(tmp_path / "new") == []
    empty = older_store(tmp_path / "empty")
    with closing(sqlite3.connect(empty)) as conn:
        conn.execute("DELETE FROM facts")
        conn.commit()
    assert started(tmp_path / "empty") == []


def test_a_store_that_cannot_be_copied_is_not_opened(tmp_path, monkeypatch):
    database = older_store(tmp_path / "data")
    before = database.read_bytes()

    def full(*_args, **_kwargs):
        raise OSError("no space left")

    monkeypatch.setattr(backup, "backup", full)
    with pytest.raises(RuntimeError, match="storage.backup_before_migration"):
        started(tmp_path / "data")
    assert database.read_bytes() == before


def test_the_check_sees_a_missing_column_and_a_missing_mark(tmp_path):
    new_store = host.import_provider_module("holographic.store").MemoryStore
    for name, change in (("column", "ALTER TABLE fact_versions DROP COLUMN src_origin"),
                         ("mark", "DELETE FROM meta WHERE key = 'graph_backfilled'")):
        store = new_store(tmp_path / f"{name}.db")
        store.add_fact(FACTS[0][0])
        store.close()
        assert backup.before_upgrade(tmp_path / f"{name}.db", tmp_path / "copies", new_store) is None
        with closing(sqlite3.connect(tmp_path / f"{name}.db")) as conn:
            conn.execute(change)
            conn.commit()
        assert backup.before_upgrade(tmp_path / f"{name}.db", tmp_path / "copies", new_store)["stats"]["tables"]["facts"] == 1
