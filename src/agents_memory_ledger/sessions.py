"""Recent turns, read budgets and change notifications. Never persist prompts, fact text or approvals here."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from collections import OrderedDict

LIMIT = 256  # hot sessions per service
_LOG = logging.getLogger(__name__)
_SCHEMA = """CREATE TABLE IF NOT EXISTS ledger_sessions (
    session TEXT PRIMARY KEY, state TEXT NOT NULL, touched INTEGER NOT NULL DEFAULT (unixepoch()))"""
_PERSIST = ("history", "read", "prior", "repeats", "shown", "documents", "opened")


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _valid_id(value):
    return type(value) is int and 0 < value < 2**63


def _checkpoint(raw):
    """Only accept display metadata from disk. In particular, a row cannot supply a notice to a model."""
    try:
        state = json.loads(raw)
        if not isinstance(state, dict) or state.keys() - set(_PERSIST):
            return None
        if type(state.get("read", 0)) is not int or state.get("read", 0) < 0:
            return None
        if "prior" in state and not re.fullmatch(r"[0-9a-f]{64}", state["prior"]):
            return None
        history = state.get("history", [])
        if type(state.get("opened", False)) is not bool or not isinstance(history, list):
            return None
        if state.get("opened") and not history:
            return None
        if any(not isinstance(turn, list) or any(not _valid_id(i) for i in turn)
               for turn in history):
            return None
        for field in ("shown", "documents"):
            values = state.get(field, {})
            if not isinstance(values, dict) or any(not re.fullmatch(r"[1-9][0-9]{0,18}", k)
                                                   or not _valid_id(int(k)) for k in values):
                return None
        if any(v is not None and not _valid_id(v) for v in state.get("shown", {}).values()):
            return None
        for stamp in state.get("documents", {}).values():
            if stamp is not None and (not isinstance(stamp, list) or len(stamp) != 2
                                      or any(type(v) is not int for v in stamp)):
                return None
        repeats = state.get("repeats", [])
        if not isinstance(repeats, list) or any(not isinstance(row, list) for row in repeats):
            return None
        if any(not _valid_id(i) or not re.fullmatch(r"[0-9a-f]{12}", digest) or type(age) is not int or age < 0
               for i, digest, age in repeats):
            return None
        return state
    except (ValueError, TypeError, RecursionError):
        return None


class Recent:
    """The keys of the sessions heard from most recently, at most *limit* of them."""

    def __init__(self, limit: int = LIMIT):
        self.limit = limit
        self._keys: OrderedDict[str, None] = OrderedDict()
        self._overflow = None

    def touch(self, key: str) -> str | None:
        """*key* heard from now; the key of the session forgotten to make room for it, or None."""
        self._keys[key] = None
        self._keys.move_to_end(key)
        if len(self._keys) > self.limit:
            return self._keys.popitem(last=False)[0]
        return None

    def __contains__(self, key):
        return key in self._keys

    def save_turn(self, key: str, state: dict) -> None:
        """Keep displaced turn metadata in a private temporary database, removed when the process closes."""
        if self._overflow is None:
            self._overflow = sqlite3.connect("", check_same_thread=False, isolation_level=None)
            self._overflow.execute("CREATE TABLE turns (session TEXT PRIMARY KEY, state TEXT)")
        self._overflow.execute("INSERT OR REPLACE INTO turns VALUES (?, ?)",
                               (key, json.dumps(state)))

    def restore_turn(self, key: str):
        if self._overflow is None:
            return None
        row = self._overflow.execute("SELECT state FROM turns WHERE session = ?", (key,)).fetchone()
        if row:
            self._overflow.execute("DELETE FROM turns WHERE session = ?", (key,))
            return json.loads(row[0])
        return None

    def close(self) -> None:
        if self._overflow is not None:
            self._overflow.close()
            self._overflow = None


class Turns:
    """All operations run under Memory's state lock. The hot tables also hold transient document notices.

    A durable checkpoint only covers the active window. It cannot authorize a write, which always requires
    the caller's own revisions. Displaced turns keep their full, process-private state until shutdown.
    """

    def __init__(self, store):
        self._store = store
        self.recent = Recent()
        self.read: dict[str, int] = {}
        self.shown: dict[str, dict[int, int | None]] = {}
        self.documents: dict[str, dict[int, tuple | None]] = {}
        self.history: dict[str, list[list[int]]] = {}
        self.recalled: dict[str, list[int]] = {}
        self.turns: dict[str, str] = {}
        self._prior: dict[str, str] = {}
        self.opened: set[str] = set()
        self.notices = {}
        self.repeats = {}
        self._tables = {"read": self.read, "shown": self.shown, "documents": self.documents,
                        "history": self.history, "turn": self.turns, "prior": self._prior,
                        "notices": self.notices, "repeats": self.repeats}
        with store._tx():
            store._write(_SCHEMA)
            store._write("DELETE FROM ledger_sessions WHERE touched < unixepoch('now', '-30 days')")

    def touch(self, key: str) -> None:
        hot = key in self.recent
        gone = self.recent.touch(key)
        if hot:
            return
        if gone is not None:
            state = {name: table.pop(gone) for name, table in self._tables.items() if gone in table}
            self.recalled.pop(gone, None)
            if gone in self.opened:
                self.opened.remove(gone)
                state["opened"] = True
            if "read" in state or "turn" in state or "prior" in state:
                self.recent.save_turn(gone, state)
        saved = self.recent.restore_turn(key)
        if saved is None and key.partition(":")[2]:
            rows = self._store.read("SELECT state FROM ledger_sessions WHERE session = ?", (_digest(key),))
            if rows:
                saved = _checkpoint(rows[0][0])
        if not saved:
            return
        if saved.pop("opened", False):
            self.opened.add(key)
        if "shown" in saved:
            saved["shown"] = {int(k): v for k, v in saved["shown"].items()}
        if "documents" in saved:
            saved["documents"] = {int(k): tuple(v) if v is not None else None for k, v in saved["documents"].items()}
        for name, value in saved.items():
            if name in self._tables:
                self._tables[name][key] = value
        if key in self.history:
            self._watch(key)

    def checkpoint(self, key: str) -> None:
        if not key.partition(":")[2] or (key not in self.read and key not in self.turns and key not in self._prior):
            return
        active = set(self.recalled.get(key, ()))
        state = {name: table[key] for name, table in self._tables.items()
                 if key in table and name in ("history", "read", "prior", "repeats")}
        for name, table in (("shown", self.shown), ("documents", self.documents)):
            if key in table:
                state[name] = {i: table[key][i] for i in active if i in table[key]}
        if key in self.turns:
            state["prior"] = _digest(self.turns[key])
        if key in self.opened:
            state["opened"] = True
        try:
            self._store.write_display_counter(
                "INSERT OR REPLACE INTO ledger_sessions (session, state) VALUES (?, ?)",
                (_digest(key), json.dumps(state, separators=(",", ":"))))
        except sqlite3.Error as exc:
            # The fact transaction has already committed. A failed checkpoint must not prompt a retry of the write.
            _LOG.warning("Session checkpoint failed (%s)", type(exc).__name__)

    def same_turn(self, key, turn):
        if key in self.turns:
            return self.turns[key] == turn
        return key in self._prior and self._prior[key] == _digest(turn)

    def other_turn(self, key, turn):
        return bool(turn and (key in self.turns or key in self._prior) and not self.same_turn(key, turn))

    def background(self, key):
        if key not in self._prior:
            self.turns.setdefault(key, "")

    def keep(self, key, ids, opens, repeat_turns):
        """Hermes opens a turn with an empty message and fills it on the next recall; a late recall joins what the agent
        read by itself meanwhile."""
        history = self.history.setdefault(key, [])
        if key in self.opened and not opens:
            history[-1] = list(dict.fromkeys([*history[-1], *ids]))
        else:
            history.append(ids)
        self.opened.add(key) if opens else self.opened.discard(key)
        del history[:-max(1, repeat_turns)]
        self._watch(key)

    def summed(self, key, was, again=(), held=()):
        """A host has put a summary in the place of what session *key*, *was* until then, had read. Of all it was given it
        knows what it was given *again*, and what its host *held* before the model. What comes next joins the turn there is."""
        if key in self.history or was in self.history:
            self.history[key] = [list(again), list(held)]
            self.opened.add(key)
            self._watch(key)
        for name in {key, was}:
            self.repeats.pop(name, None)
            if name != key:
                self.history.pop(name, None), self.recalled.pop(name, None), self.opened.discard(name)

    def _watch(self, key):
        self.recalled[key] = list(dict.fromkeys(i for turn in self.history[key] for i in turn))
