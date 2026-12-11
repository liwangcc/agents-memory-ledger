"""The sessions a long-running service keeps word of: the most recent LIMIT, by when each last sent a message or a
call, and the oldest forgotten when another comes. What core.Memory keeps of a session (its read budget, what it was
shown, the facts it is told changes of, its turn) goes with it; a session heard from again after that starts over as a
new one would."""
from __future__ import annotations

from collections import OrderedDict

# Agents on one machine have a few sessions each at a time: this many is days of them, kilobytes of what is kept
LIMIT = 256


class Recent:
    """The keys of the sessions heard from most recently, at most *limit* of them."""

    def __init__(self, limit: int = LIMIT):
        self.limit = limit
        self._keys: OrderedDict[str, None] = OrderedDict()

    def touch(self, key: str) -> str | None:
        """*key* heard from now; the key of the session forgotten to make room for it, or None."""
        self._keys[key] = None
        self._keys.move_to_end(key)
        if len(self._keys) > self.limit:
            return self._keys.popitem(last=False)[0]
        return None
