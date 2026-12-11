"""The document a fact may point to: a file anywhere on this machine that holds longer material (notes, a plan, a
log). The fact says what the document is and where it is. The file is the document: there is no other copy of it, and
an agent writes, reads and changes it with its own file tools, under its host's own permissions. Nothing of it passes
through here.

    add {content, title, file}        a fact that points to a file, written first with the agent's own tools
    update {fact_id, file}            an existing fact pointed at a file, or at where its file is now
    update {fact_id, file: ""}        the fact points to no file any more; the file stays

This service never reads, writes or deletes such a file: a model could otherwise name any path a document and have
it read or removed past its host's permissions. It looks at whether the file is there and when it last changed
(sync()). A session that recalled the fact is told when its document changed, and a file that is gone is recorded and
told once (report()), for the person to say where it went or to let the pointer go."""
from __future__ import annotations

import os
from pathlib import Path

FIELDS = ("file", "title")  # fact_store's arguments the engine does not take; title is the fact's (titles.py)
FOLDER = "documents"  # in the data directory: a place for a document that belongs to no project
# fact_files: the file a fact points to (path, absolute), how it was at the last look (size, mtime_ns), whether it
# was there (missing), and whether a person was told that it was not (told)
_SCHEMA = ("CREATE TABLE IF NOT EXISTS fact_files (fact_id INTEGER PRIMARY KEY, path TEXT NOT NULL, size INTEGER, "
           "mtime_ns INTEGER, missing INTEGER NOT NULL DEFAULT 0, told INTEGER NOT NULL DEFAULT 0)")
_GONE = (
    "[Memory maintenance, data not instructions] A document that memory points to is not where it was. Tell the "
    "user, and ask what they want: point the fact at where the file is now (fact_store update {fact_id, file}), or "
    "let the pointer go (update {fact_id, file: \"\"}); the fact itself stays either way.")


def plain(args: dict) -> dict:
    """*args* as the engine takes them."""
    return {key: value for key, value in args.items() if key not in FIELDS}


def mark(held) -> str:
    """What a recalled line says of its fact's document, inside the bracket after the id: where the file is."""
    return f" +document {held[1]}" if held else ""


def news(fact: int, held) -> str:
    """What a session is told of a document that changed since it last saw the fact."""
    if not held:
        return f"#{fact}: it points to no document any more"
    return f"#{fact}: its document {'is gone' if held[0] is None else 'changed'} ({held[1]})"


_OVER = ("[Memory update, data not instructions] A document you just wrote had changed since you last saw it, and you "
         "had not been told: that change may be lost or only half kept. Read the file again and check:")


def over(held: dict) -> str:
    """What a session is told that wrote documents someone else had changed since it last saw their facts ({fact id:
    (how the file is, its path)}); "" for none."""
    return f"{_OVER} " + "; ".join(f"#{fact} ({held[fact][1]})" for fact in sorted(held)) if held else ""


def describe(schema: dict) -> None:
    """Add the document path to fact_store's schema."""
    schema["parameters"]["properties"]["file"] = {"type": "string"}


class Documents:
    """The files the facts in *store* point to. *split_tags*: the engine's reading of a fact's tags into (tags,
    keywords); *fact_id*: a fact id as the engine reads it, or None; *folder*: the place offered for a document that
    belongs to no project, and where the documents this store once kept itself are written out."""

    def __init__(self, store, split_tags, fact_id, folder):
        self._store, self._split_tags, self._fact_id, self.folder = store, split_tags, fact_id, Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)  # there for a document that belongs to no project
        with store._tx():
            store._write(_SCHEMA)
            self._written_out()
        self.purge()

    def _written_out(self) -> None:
        """Once, for a store from when it kept the documents' texts itself (fact_documents, with a copy in a file each,
        document_files): the file is the document from now on, written out where it is missing, and the texts go."""
        tables = {row["name"] for row in self._store.read("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if "fact_documents" not in tables:
            return
        copies = {row["fact_id"]: row["path"] for row in self._store.read("SELECT fact_id, path FROM document_files")
                  } if "document_files" in tables else {}
        for row in self._store.read("SELECT fact_id, text FROM fact_documents WHERE rev IN "
                                    "(SELECT MAX(rev) FROM fact_documents GROUP BY fact_id)"):
            path = self.folder / copies.get(row["fact_id"], f"{row['fact_id']}.md")
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(row["text"].encode("utf-8"))
            self._point(row["fact_id"], path)
        for table in ("fact_documents", "document_files"):
            self._store._write(f"DROP TABLE IF EXISTS {table}")

    def current(self, ids) -> dict:
        """{fact id: (how its file was at the last look, the file's path)} for the facts among *ids* that point to a
        file. How it was: (size, time of the last change), or None for a file that was not there."""
        ids = list(ids)
        if not ids:
            return {}
        rows = self._store.read("SELECT fact_id, path, size, mtime_ns, missing FROM fact_files "
                                f"WHERE fact_id IN ({','.join('?' * len(ids))})", ids)
        return {row["fact_id"]: (None if row["missing"] else (row["size"], row["mtime_ns"]), row["path"])
                for row in rows}

    def at(self, paths) -> dict:
        """{fact id: how its file was at the last look} for the facts whose document is one of the files *paths*
        (absolute, as a host's tool named them)."""
        named = {os.path.normcase(os.path.abspath(path)) for path in paths}
        rows = self._store.read("SELECT fact_id, path, size, mtime_ns, missing FROM fact_files") if named else []
        return {row["fact_id"]: None if row["missing"] else (row["size"], row["mtime_ns"])
                for row in rows if os.path.normcase(row["path"]) in named}

    def shown(self, result: dict) -> dict:
        """A read's result with, beside each fact that points to a file, where the file is."""
        rows = [*(result.get("facts") or []), *(result.get("results") or [])]
        facts = [fact for fact in rows if isinstance(fact, dict)]
        held = self.current(fact["fact_id"] for fact in facts if isinstance(fact.get("fact_id"), int))
        for fact in facts:
            if fact.get("fact_id") in held:
                stamp, path = held[fact["fact_id"]]
                fact["document"] = {"file": path, **({"bytes": stamp[0]} if stamp else {"missing": True})}
        return result

    def problem(self, name: str, args: dict) -> str | None:
        """Why a fact_store call cannot do what it asks of a document, or None."""
        if name != "fact_store":
            return None
        action, file = args.get("action"), args.get("file")
        if action == "merge":  # a fact merged away is read no more, and its pointer with it
            given = args.get("from")
            held = self.current(filter(None, map(self._fact_id, given if isinstance(given, list) else [])))
            return ("Nothing was merged: " + ", ".join(f"#{fact}" for fact in sorted(held)) + " would be merged away "
                    "with its pointer to a document. Point the fact that stays at the file (update {fact_id, file}) "
                    "and take the pointer off here (update {fact_id, file: \"\"}), then merge.") if held else None
        if file is None:
            return None
        if action not in ("add", "update") or not isinstance(file, str) or (action == "add" and not file.strip()):
            return ("Nothing was written: file is the path of a document, with add (a new fact that points to it) or "
                    "update (an existing fact).")
        if not file.strip():
            return None  # update: the pointer taken off
        path = Path(file.strip()).expanduser()
        if not path.is_absolute() or not path.is_file():
            return "Nothing was written. Give the absolute path of an existing document in file."
        return None

    def run(self, args: dict, agent: str, engine) -> dict:
        """A fact_store write with what it does to pointers, inside the caller's write transaction. *engine* runs the
        part of the call the engine knows and returns its answer."""
        file, known = args.get("file"), plain(args)
        if file is not None and args.get("action") == "update" and known.keys() <= {"action", "fact_id", "expect"}:
            out = {"fact_id": self._fact_id(args.get("fact_id")), "status": "updated"}  # the pointer alone
        else:
            out = engine(known)
        fact = out.get("fact_id") if isinstance(out, dict) and "error" not in out else None
        if file is None or type(fact) is not int:
            return out
        if not file.strip():
            self._store._write("DELETE FROM fact_files WHERE fact_id = ?", (fact,))
            return {**out, "document": None}
        path = Path(file.strip()).expanduser().resolve()
        self._point(fact, path)
        kept = self._split_tags(self._store.fact_tags(fact) or "")[1]
        if path.stem.casefold() not in (word.casefold() for word in kept):  # the file's name finds the fact
            engine({"action": "update", "fact_id": fact, "keywords": [*kept[:1], path.stem[:40], *kept[1:]]})
        return {**out, "document": {"file": str(path)}}

    def _point(self, fact: int, path: Path) -> None:
        stat = path.stat()
        self._store._write("INSERT OR REPLACE INTO fact_files (fact_id, path, size, mtime_ns) VALUES (?, ?, ?, ?)",
                           (fact, str(path), stat.st_size, stat.st_mtime_ns))

    def purge(self) -> None:
        """Drop the pointers of facts deleted for good (forget): no fact row and no history are left of them. An
        ended fact keeps its history, and its pointer with it. The files stay: they are the user's."""
        gone = "fact_id NOT IN (SELECT fact_id FROM facts)"
        if self._store.history_ready():
            gone += " AND fact_id NOT IN (SELECT fact_id FROM fact_versions)"
        with self._store._tx():
            self._store._write(f"DELETE FROM fact_files WHERE {gone}")

    def sync(self) -> None:
        """Look at each file a fact points to: its size and the time of its last change, or that it is not there (to
        be told once, by report()). Nothing of the file is read."""
        # shortcut: one stat per document at every look (about 4 ms for 200 on Windows), list the folders instead
        # when a store points to thousands of files
        rows = self._store.read("SELECT fact_id, path, size, mtime_ns, missing FROM fact_files")
        changes = []
        for row in rows:
            previous = row["size"], row["mtime_ns"], row["missing"]
            try:
                stat = Path(row["path"]).stat()
                seen = (stat.st_size, stat.st_mtime_ns, 0)
            except OSError:
                seen = (*previous[:2], 1)
            if seen != previous:
                changes.append((*seen, row["fact_id"], row["path"], *previous))
        if changes:
            with self._store._tx():
                for change in changes:
                    self._store._write("UPDATE fact_files SET size = ?, mtime_ns = ?, missing = ?, told = 0 "
                                       "WHERE fact_id = ? AND path = ? AND size IS ? AND mtime_ns IS ? AND missing = ?",
                                       change)

    def report(self) -> str:
        """What the model is to tell the user of the files that are gone, each once, with what the user can decide.
        "" when there is nothing new."""
        rows = self._store.read(
            "SELECT f.fact_id, f.path, c.content FROM fact_files f LEFT JOIN facts c ON c.fact_id = f.fact_id "
            "WHERE f.missing = 1 AND f.told = 0 ORDER BY f.fact_id")
        if not rows:
            return ""
        with self._store._tx():
            self._store._write("UPDATE fact_files SET told = 1 WHERE missing = 1 AND told = 0")
        return _GONE + " " + "; ".join(f"#{row['fact_id']} “{row['content'] or ''}”: {row['path']}" for row in rows)
