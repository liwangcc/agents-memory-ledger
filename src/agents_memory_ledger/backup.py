"""Counts, a restorable copy and the restore of a fact store file, for before and after a migration. None of
them opens the file with the engine, so the source is never migrated or rewritten, and stats() reads no fact text."""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path


def _read_only(database: Path) -> sqlite3.Connection:
    return sqlite3.connect(database.resolve(strict=True).as_uri() + "?mode=ro", uri=True, timeout=10.0)


def stats(database: Path) -> dict:
    """What the file is and how many rows each table holds."""
    database = Path(database)
    with closing(_read_only(database)) as conn:
        names = [row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        tables = {name: conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0] for name in names}
        columns = {row[1] for row in conn.execute("PRAGMA table_info(facts)")}
        vectors = (conn.execute("SELECT COUNT(*) FROM facts WHERE hrr_vector IS NOT NULL").fetchone()[0]
                   if "hrr_vector" in columns else None)
        size = sum(f.stat().st_size for f in (database, database.with_name(database.name + "-wal")) if f.is_file())
        return {"file": database.name, "bytes": size,
                "journal_mode": conn.execute("PRAGMA journal_mode").fetchone()[0],
                "user_version": conn.execute("PRAGMA user_version").fetchone()[0],
                "tables": tables, "facts_with_hrr_vector": vectors}


def _copy(source: sqlite3.Connection, target: Path) -> None:
    """SQLite's online backup: a consistent copy while others have either file open, the WAL included."""
    with closing(sqlite3.connect(target, timeout=10.0)) as copy:
        source.backup(copy)
        # quick_check: the full check evaluates the engine's SQL function, which this connection does not have
        result = copy.execute("PRAGMA quick_check").fetchone()[0]
    if result != "ok":
        raise RuntimeError(f"{target.name} failed SQLite's check after the copy: {result}")


def backup(database: Path, out_dir: Path, *, export_json: bool = False) -> dict:
    """Copy *database* to out_dir/<name>.pre-standalone-<time>.db and write its report beside it. With
    export_json, also the rows of every table as JSON (fact text included: keep it out of any repository)."""
    database, out_dir = Path(database), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{database.stem}.pre-standalone-{time.strftime('%Y%m%d-%H%M%S')}.db"
    if target.exists():
        raise FileExistsError(target)
    with closing(_read_only(database)) as source:
        _copy(source, target)
    before, after = stats(database), stats(target)
    if before["tables"] != after["tables"]:
        raise RuntimeError("The copy does not hold the same rows as the source (was it written during the copy?)")
    report = {"source": str(database.resolve()), "backup": str(target.resolve()), "stats": after}
    target.with_suffix(".report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if export_json:
        report["export"] = str(_export(target).resolve())
    return report


def _export(database: Path) -> Path:
    target = database.with_suffix(".export.json")
    with closing(_read_only(database)) as conn:
        conn.row_factory = sqlite3.Row
        # rowid tables only: FTS indexes and their shadow tables are rebuilt from these
        names = [row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
            "AND name NOT LIKE '%_fts%' ORDER BY name")]
        rows = {name: [{k: v for k, v in dict(row).items() if not isinstance(v, bytes)}
                       for row in conn.execute(f'SELECT * FROM "{name}"')] for name in names}
    target.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return target


def unreadable(database: Path) -> bool:
    """SQLite cannot read this file as a database at all (damaged, or not a database). A file that is merely
    busy or locked is not judged."""
    if not Path(database).is_file():
        return False
    try:
        with closing(sqlite3.connect(database, timeout=5.0)) as conn:
            conn.execute("PRAGMA schema_version").fetchone()
    except sqlite3.OperationalError:
        return False
    except sqlite3.DatabaseError:
        return True
    return False


def restore(backup_file: Path, database: Path) -> dict:
    """Put a backup back as *database*. Stop the memory service and every agent using the store first. The copy
    goes through SQLite, so a write-ahead log left beside the old file cannot be replayed over the restored one.
    A target SQLite cannot read is set aside first under another name, with its -wal and -shm: nothing is
    deleted."""
    backup_file, database = Path(backup_file), Path(database)
    result = {}
    if unreadable(database):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for suffix in ("", "-wal", "-shm"):
            damaged = database.with_name(database.name + suffix)
            if damaged.exists():
                damaged.rename(database.with_name(f"{database.name}.damaged-{stamp}{suffix}"))
        result["set_aside"] = str(database.with_name(f"{database.name}.damaged-{stamp}").resolve())
    with closing(_read_only(backup_file)) as source:
        _copy(source, database)
    return {"restored": str(database.resolve()), **result, "stats": stats(database)}
