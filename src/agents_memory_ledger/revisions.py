"""The revision (rev) of each current fact: this service's own number for a fact as it shows, its text and the lines
its file shows (title, keywords, origin, about, category, tags, since, file). One counter for the whole store, never
reused, and a fact takes the next one whenever any of that changed. The engine's versions count changes of the text
only (it edits keywords, tags and category in place), so two agents could overwrite each other's keywords unseen. A
write through the tool is held to the rev in expect (core), a write to a fact's file to the rev in it (mapped.py)."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

# fact_revisions: one row each time a fact came to show something else. digest: of what it shows ('': it is no current
# fact from then on, it ended or is gone). size, mtime_ns: its file as this service last wrote or read it (NULL: still
# to be written, mapped.py). No text is kept here.
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS fact_revisions (rev INTEGER PRIMARY KEY AUTOINCREMENT, fact_id INTEGER NOT NULL, "
    "digest TEXT NOT NULL, at TEXT NOT NULL, agent TEXT NOT NULL DEFAULT '', via TEXT NOT NULL DEFAULT '', "
    "size INTEGER, mtime_ns INTEGER)",
    "CREATE INDEX IF NOT EXISTS idx_fact_revisions_fact ON fact_revisions(fact_id)")


def digest(fields: dict) -> str:
    return hashlib.sha256(json.dumps(fields, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def names(value: str) -> list[str]:
    """The names of an about line, each once, in one order."""
    found = {name.casefold(): name for name in (" ".join(part.split()) for part in value.split(",")) if name}
    return [found[key] for key in sorted(found)]


class Revisions:
    """The revisions of the facts in *store*. *engine*: engine/semantic, for its reading of tags."""

    def __init__(self, store, engine):
        self._store, self._split_tags = store, engine.split_tags
        with store._tx():
            for statement in _SCHEMA:
                store._write(statement)
        # the current facts: {fact id: (its revision, the digest of what it shows)}. mapped.py holds this very dict.
        self.now: dict[int, tuple[int, str]] = {}
        self._stamp = None  # the store's facts_version() when the revisions were last brought up to it
        self._recorded = None  # transaction stamp for which record() already reconciled every fact
        self.passes = 0  # how often every fact was read to bring the revisions up, for /v1/diagnostics

    def _heads(self, ids=None):
        where, params = "", ()
        if ids is not None:
            params = tuple(ids)
            if not params:
                return []
            where = f"WHERE fact_id IN ({','.join('?' * len(params))})"
        return self._store.read("SELECT rev, fact_id, digest, size, mtime_ns FROM fact_revisions WHERE rev IN "
                                f"(SELECT MAX(rev) FROM fact_revisions {where} GROUP BY fact_id)", params)

    def latest(self, ids) -> dict:
        """Persisted revisions, including the revision at which an existing history ended or was merged."""
        return {row["fact_id"]: row["rev"] for row in self._heads(ids)}

    def load(self, rows=None) -> list[tuple]:
        """Publish a committed snapshot into the dictionary shared with the file mapper."""
        current = {r["fact_id"]: r for r in (self._heads() if rows is None else rows) if r["digest"]}
        moved = []
        for fact in self.now.keys() - current.keys():
            del self.now[fact]
            moved.append((fact, True, None, None))
        for fact, row in current.items():
            if self.now.get(fact, (0, ""))[0] != row["rev"]:
                self.now[fact] = (row["rev"], row["digest"])
                moved.append((fact, False, row["size"], row["mtime_ns"]))
        return moved

    def record(self, agent: str = "", via: str = "tool", force=()) -> None:
        """Record revisions on the writer's connection, inside its transaction. Publish nothing before commit."""
        store = self._store
        self.passes += 1
        heads = {r["fact_id"]: r["digest"] for r in self._heads()}
        current = self.fields()
        history = {r[0] for r in store.read("SELECT DISTINCT fact_id FROM fact_versions")} if store.history_ready() else set()
        at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for fact in sorted(current.keys() | history | heads.keys()):
            mark = digest(current[fact]) if fact in current else ""
            if heads.get(fact) != mark or fact in force:
                store._write("INSERT INTO fact_revisions (fact_id, digest, at, agent, via) VALUES (?, ?, ?, ?, ?)",
                             (fact, mark, at, agent, via))
            if fact not in current and fact not in history:
                store._write("DELETE FROM fact_revisions WHERE fact_id = ?", (fact,))
        self._recorded = store.facts_version()

    def bring_up(self, agent: str = "", via: str = "tool"):
        """Reconcile legacy writers and read one committed snapshot. An unchanged store needs no scan."""
        if self.up_to_date():
            return None
        with self._store._tx():
            if self._store.facts_version() != self._recorded:
                self.record(agent, via)
            rows = self._heads()
            stamp = self._store.facts_version()
        self._stamp = stamp
        return self.load(rows)

    def up_to_date(self) -> bool:
        """Whether the store is as it was when the revisions were last brought up to it."""
        return self._store.facts_version() == self._stamp

    def seen(self) -> None:
        """The store as it is now is the one the revisions are up to (a write of this service's own, noted)."""
        self._stamp = self._store.facts_version()

    def top(self) -> int:
        """The last revision this store gave out. Not the highest one it still has rows of: a fact deleted for good
        takes its rows with it, and a backup from before would look like the store the revisions were taken from."""
        rows = self._store.read("SELECT seq FROM sqlite_sequence WHERE name = 'fact_revisions'")
        return rows[0][0] if rows else 0

    def revs(self, ids) -> dict:
        """{fact id: its revision, None for a fact that is no current fact (ended, or gone)}."""
        return {fact: self.now[fact][0] if fact in self.now else None for fact in ids}

    def had(self, fact: int, mark: str) -> bool:
        """Whether *fact* showed what *mark* digests at some revision."""
        return bool(self._store.read("SELECT 1 FROM fact_revisions WHERE fact_id = ? AND digest = ?", (fact, mark)))

    def note_file(self, rev: int, stat: tuple) -> None:
        """The file of revision *rev* as this service wrote it: (size, mtime_ns)."""
        self._store._write("UPDATE fact_revisions SET size = ?, mtime_ns = ? WHERE rev = ?", (*stat, rev))

    def fields(self, only=None) -> dict:
        """{fact id: what it shows} of the current facts, of those in *only* when given: title, keywords (without the
        title), origin, about, category, tags, since, file, body."""
        ids = list(only) if only is not None and len(only) <= 500 else []
        if only is not None and not only:
            return {}
        marks = f"({','.join('?' * len(ids))})"
        read, store = self._store.read, self._store
        rows = read("SELECT fact_id, content, category, tags FROM facts" + (f" WHERE fact_id IN {marks}" if ids else ""),
                    ids)
        about: dict[int, list] = {}
        for row in read("SELECT fe.fact_id, e.name FROM fact_entities fe JOIN entities e ON e.entity_id = fe.entity_id"
                        + (f" WHERE fe.fact_id IN {marks}" if ids else ""), ids):
            about.setdefault(row[0], []).append(row[1] or "")
        origins = store.origins([row["fact_id"] for row in rows])
        since = {row[0]: row[1] for row in read(
            "SELECT fact_id, valid_from FROM fact_versions WHERE status = 'current'"
            + (f" AND fact_id IN {marks}" if ids else ""), ids)} if store.history_ready() else {}
        files = {row[0]: row[1] for row in read(
            "SELECT fact_id, path FROM fact_files" + (f" WHERE fact_id IN {marks}" if ids else ""), ids)}
        out = {}
        for row in rows:
            fact = row["fact_id"]
            tags, words = self._split_tags(row["tags"])
            out[fact] = {"title": (words or [""])[0], "keywords": words[1:],
                         "origin": (origins.get(fact) or {}).get("origin") or "",
                         "about": names(",".join(about.get(fact, []))), "category": row["category"] or "general",
                         "tags": " ".join((tags or "").split()), "since": since.get(fact) or "",
                         "file": files.get(fact) or "", "body": (row["content"] or "").strip()}
        return out if only is None or ids else {fact: out[fact] for fact in only if fact in out}
