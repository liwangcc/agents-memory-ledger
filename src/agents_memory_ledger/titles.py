"""A fact's title: the few words that name it most exactly, kept as the first of its keywords. It is given with
`title` on a write. A write that replaces a fact's keywords (update) or drops them (change) leaves its title first;
only a write that gives another title changes it. A new document must have one, since its file is named for it. Where
facts are listed as `#id=label` (recall's pointers, the catalog), a fact too long to be its own label is listed by
its title, and one with a document is marked +document."""
from __future__ import annotations

import re

from . import documents

CHARS = 40  # the engine's limit for one keyword, and short enough for a file's name
_TAKES = ("add", "update", "change", "correct", documents.ACTION)  # fact_store's actions that take a title
_LISTED = re.compile(r"^#(\d+)=(.*)$", re.M)  # a fact listed by its label


def describe(schema: dict) -> None:
    """Add the title to fact_store's schema."""
    schema["parameters"]["properties"]["title"] = {"type": "string", "description": (
        f"Required with 'add'. The fact's title: the few words that name it most exactly (up to {CHARS} characters), "
        "such as 'Release plan' or 'Mom's birthday'. It is kept first among the fact's keywords, lists the fact where "
        "recall shows #id=label, and names the file of the fact's document. With update, change or correct it "
        "renames the fact.")}
    # the engine's own line for add, which knows no title
    schema["description"] = schema["description"].replace("add {content, origin,", "add {content, title, origin,")
    schema["description"] += (
        "\n• Every new fact needs a title (add {content, title, …}): the few words that name it most exactly. Recall "
        "lists a longer fact by it, and a document's file is named for it. Other keywords can change; the title "
        "stays until a write gives another.")


class Titles:
    """The titles of the facts in *store*. *orig*: the engine, for its reading of a fact's keywords; *fact_id*: a
    fact id as the engine reads it, or None; *held*: of some facts, those that have a document (Documents.current)."""

    def __init__(self, store, orig, fact_id, held):
        self._store, self._split_tags, self._fact_id, self._held = store, orig._split_tags, fact_id, held

    def _keywords(self, fact) -> list | None:
        """The keywords of a current fact; None when *fact* is none."""
        tags = self._store.fact_tags(fact) if fact is not None else None
        return None if tags is None else self._split_tags(tags)[1]

    def of(self, fact) -> str:
        """The title of *fact*: the first of its keywords, "" when it has none."""
        return (self._keywords(fact) or [""])[0]

    def problem(self, name: str, args: dict) -> str | None:
        """Why a fact_store call cannot do what it asks of a title, or lacks one it needs; else None."""
        if name != "fact_store":
            return None
        action, title, text = args.get("action"), args.get("title"), args.get("document")
        if title is not None and action not in _TAKES:
            return "Nothing was written: title goes with add, update, change, correct or document."
        if title is not None and not (isinstance(title, str) and documents.file_name(title) and len(title) <= CHARS):
            return (f"Nothing was written: title is the few words that name the fact most exactly, at most {CHARS} "
                    "characters.")
        fact = self._named(args)
        if title or self.of(fact):
            return None
        if action == "add":  # a new fact, or one that replaces a fact that had no title
            return ("Nothing was written: a new fact needs a title. Send it again with title: the few words that "
                    f"name it most exactly (at most {CHARS} characters), such as 'Mom's birthday'.")
        if action == documents.ACTION and isinstance(text, str) and text.strip() and fact not in self._held([fact]):
            return ("Nothing was written: a new document needs a title. Give the few words that name it in title "
                    f"(at most {CHARS} characters): its file is named for it, and it finds the fact.")
        return None

    def _named(self, args: dict) -> int | None:
        """The fact a write names: fact_id, or the one an add replaces (supersedes)."""
        return self._fact_id(args.get("fact_id")) or self._fact_id(args.get("supersedes"))

    def known(self, args: dict) -> dict:
        """A fact_store call as it is previewed and run: title is the title the fact has or gets, and it is first
        among the keywords the engine is given (it keeps the first twelve). With none given, change drops those the
        fact had, so the title alone stays; an update that renames keeps them."""
        title, named = args.get("title") or "", self._named(args)
        want, action, given = title or self.of(named), args.get("action"), args.get("keywords")
        known = {**args, **({"title": want} if want else {})}
        if given is not None or action == "change" or (title and action == "add"):
            rest = given or []
        elif title and action == "update":
            rest = [word for word in self._keywords(named) or [] if word.casefold() != title.casefold()]
        else:
            rest = None
        if want and rest is not None and action in ("add", "update", "change", "correct"):
            known["keywords"] = f"{want}, {rest}" if isinstance(rest, str) else [want, *rest]
        return known

    def run(self, args: dict, inner, engine) -> dict:
        """A fact_store write with what it does to titles, inside the caller's write transaction. *inner* runs the
        write as known() gives it (a new document's file is named for the title); *engine* runs a call the engine
        knows. Afterwards the title is the first of the fact's keywords, whatever the write made of them."""
        known, named = self.known(args), self._named(args)
        want = known.get("title")
        out = inner(known)
        kept = self._keywords(named) if want and isinstance(out, dict) and "error" not in out else None
        if kept is not None and kept[:1] != [want]:
            others = [word for word in kept if word.casefold() != want.casefold()]
            engine({"action": "update", "fact_id": named, "keywords": [want, *others]})
        return out

    def listed(self, text: str) -> str:
        """*text* with its `#id=label` lines as they are shown: a fact that is its own label stays so (the line is
        the fact); a longer one is listed by its title when it has one; one with a document is marked +document."""
        ids = {int(found[1]) for found in _LISTED.finditer(text or "")}
        if not ids:
            return text
        rows = {row["fact_id"]: row for row in self._store.read(
            f"SELECT fact_id, content, tags FROM facts WHERE fact_id IN ({','.join('?' * len(ids))})", list(ids))}
        held = self._held(ids)

        def line(found) -> str:
            fact, label = int(found[1]), found[2]
            row = rows.get(fact)
            if row is None:
                return found[0]
            title = (self._split_tags(row["tags"])[1] or [""])[0]
            if title and label != " ".join((row["content"] or "").split()):
                label = title
            return f"#{fact}={label}" + (" +document" if fact in held else "")

        return _LISTED.sub(line, text)
