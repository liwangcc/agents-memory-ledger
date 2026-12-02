"""stats, backup and restore of a store file: read-only on the source, no fact text in the counts."""
import json

from agents_memory_ledger import backup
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
