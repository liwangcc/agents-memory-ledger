"""The standing memory: the few lines the user wants every agent to have in every session, whatever the message is
about (a rule for all their work, a preference, who they are). Recall gives a fact when a message is about it; a rule
has to be there when it is not.

It is plain text, one entry a line, in the data directory (standing.md), at most LIMIT characters: what Hermes' USER.md
holds, for every agent. The user writes it on the settings page or in an editor. A model may add a line the user
stated, and a person is asked each time: these lines are followed, not weighed as data, so nothing gets among them
unseen. A model changes or removes none; that is the user's.

An agent is shown it with the first message of a session, again when it changed, at once where its host says that the
session's context was summarised (Memory.compacted), and again every REFRESH messages (not every host says so, and what
was said at the start goes). What it was shown before stays in its
context, so the text says that it replaces that, and a session is told once when the user emptied it. Hermes takes it
into its system prompt."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

FILE = "standing.md"
LIMIT = 1375  # characters in all: as many as Hermes' USER.md, about 500 tokens in every session
LINE = 200  # characters of one entry a model adds
REFRESH = 30  # messages of a session after which it is shown again
ACTION = "standing"  # fact_store's action that adds a line
_HEAD = ("[Standing memory: what the user set for every session. These lines replace any shown earlier. Follow them "
         "unless the user says otherwise now.]")
_CLEARED = "[Standing memory: the user emptied it. The lines shown earlier in this session no longer hold.]"
# standing_shown: the text a session was last shown (its digest), and its messages since
_SCHEMA = ("CREATE TABLE IF NOT EXISTS standing_shown (session TEXT PRIMARY KEY, digest TEXT NOT NULL, "
           "turns INTEGER NOT NULL DEFAULT 0, at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")


def describe(schema: dict) -> None:
    """Add the action to fact_store's schema."""
    schema["parameters"]["properties"]["action"]["enum"].append(ACTION)
    schema["description"] += (
        f"\n• standing {{content}} — add one line (up to {LINE} characters) to the standing memory: what every agent "
        "is shown at the start of every session. Only for a rule or a preference the user states for all their work, "
        "in their words (\"always …\", \"from now on …\", \"never …\"), or who they are; the user is asked each time. "
        f"It holds {LIMIT} characters in all and you cannot change or remove a line: the user does that on the "
        "settings page. Anything about one project, one task or one fact is a fact (add).")


def _entries(text: str) -> list[str]:
    """The entries of a standing text: its lines, without the bullet a person may have put before them."""
    lines = (line.strip().removeprefix("- ").removeprefix("* ").strip() for line in text.splitlines())
    return [line for line in lines if line]


def entries(data_dir) -> list[str]:
    """The standing memory of *data_dir*, line by line."""
    path = Path(data_dir) / FILE
    return _entries(path.read_text(encoding="utf-8-sig")) if path.is_file() else []


class Standing:
    """The standing memory in *data_dir*. *store*: the fact store, for what each session was shown; *screen*: the
    engine's reason not to store a text a model gives (an instruction to the model, a credential), or None."""

    def __init__(self, data_dir, store, screen):
        self.path, self._store, self._screen = Path(data_dir) / FILE, store, screen
        with store._tx():
            store._write(_SCHEMA)
            store._write("DELETE FROM standing_shown WHERE at < datetime('now', '-30 days')")

    def entries(self) -> list[str]:
        return entries(self.path.parent)

    def state(self) -> dict:
        """The standing memory as the settings page shows it."""
        text = "\n".join(self.entries())
        return {"text": text, "used": len(text), "limit": LIMIT, "file": str(self.path)}

    def write(self, text: str) -> dict:
        """The user's own text, whole, in place of what was there. Raises ValueError when it is longer than LIMIT."""
        kept = "\n".join(_entries(text))
        if len(kept) > LIMIT:
            raise ValueError(f"The standing memory is {len(kept)} characters; at most {LIMIT}. It goes into every "
                             "session of every agent: keep the lines that matter everywhere.")
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(kept + ("\n" if kept else ""), encoding="utf-8", newline="\n")
        os.replace(temporary, self.path)
        return self.state()

    def block(self) -> str:
        """The standing memory as an agent is shown it; "" when there is none."""
        entries = self.entries()
        return "\n".join([_HEAD, *(f"- {entry}" for entry in entries)]) if entries else ""

    def due(self, session: str) -> str:
        """What to show session *session* with this message: the standing memory when it has not seen it as it is
        now, or not for REFRESH messages; that it was emptied, once, when it had been shown lines; else ""."""
        block = self.block()
        digest = hashlib.sha256(block.encode("utf-8")).hexdigest()[:16]
        with self._store._tx():
            seen = self._store.read("SELECT digest, turns FROM standing_shown WHERE session = ?", (session,))
            if not block and (not seen or seen[0]["digest"] == digest):
                return ""
            if seen and seen[0]["digest"] == digest and seen[0]["turns"] + 1 < REFRESH:
                self._store.write_display_counter("UPDATE standing_shown SET turns = turns + 1 WHERE session = ?",
                                                  (session,))
                return ""
            self._store.write_display_counter(
                "INSERT OR REPLACE INTO standing_shown (session, digest, turns) VALUES (?, ?, 0)", (session, digest))
        return block or _CLEARED

    def forget(self, session: str) -> bool:
        """A summary took the place of the lines *session* was shown: due() shows them again. Whether there were any."""
        if not self.block() or not self._store.read("SELECT 1 FROM standing_shown WHERE session = ?", (session,)):
            return False
        with self._store._tx():
            self._store.write_display_counter("DELETE FROM standing_shown WHERE session = ?", (session,))
        return True

    def problem(self, name: str, args: dict) -> str | None:
        """Why a model's line cannot be added, or None."""
        if name != "fact_store" or args.get("action") != ACTION:
            return None
        line = args.get("content")
        if not isinstance(line, str) or len(line.strip().splitlines()) != 1 or len(line.strip()) > LINE:
            return (f"Nothing was written: standing takes one line in content, at most {LINE} characters: the rule or "
                    "preference as the user stated it.")
        reason = self._screen(line.strip())
        if reason:
            return f"Nothing was written: {reason}."
        entries = self.entries()
        if line.strip() not in entries and len("\n".join([*entries, line.strip()])) > LIMIT:
            return (f"Nothing was written: the standing memory is full ({len(chr(10).join(entries))} of {LIMIT} "
                    "characters) and only the user changes it, on the settings page. Tell them; meanwhile keep this "
                    "as a fact (add).")
        return None

    def directive(self, args: dict, who: str, words, orig) -> dict:
        """What a person approves before a model's line is added: the line, and where it will be shown."""
        return {"action": "approve", "message": words.standing(orig, who, str(args.get("content") or "").strip())}

    def add(self, line: str) -> dict:
        """Add a model's line (checked by problem(), approved by a person); one that is there already stays as it is."""
        entries, line = self.entries(), line.strip()
        if line in entries:
            return {"status": "standing_exists", "standing": self.state()}
        return {"status": "standing_added", "standing": self.write("\n".join([*entries, line]))}
