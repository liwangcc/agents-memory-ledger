"""Bound in-memory session state and retain displaced turns in a process-private temporary database."""
from __future__ import annotations

import json
import sqlite3
from collections import OrderedDict

# Agents on one machine have a few sessions each at a time: this many is days of them, kilobytes of what is kept
LIMIT = 256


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
