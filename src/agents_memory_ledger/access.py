"""Serialize engine work, allowing different sessions to overlap their sidecar waits."""
from __future__ import annotations

import threading
from contextlib import contextmanager


class EngineAccess:
    """One thread runs local engine code. A waiting recall keeps its session and excludes tools and shutdown.

    The first recall in an overlapping group synchronizes mapped files. No member may import a file change
    while another member has an unfinished selection based on the previous revision.
    """

    def __init__(self):
        self._gate = threading.Condition()
        self._sessions = set()
        self._queued = 0

    @contextmanager
    def recall(self, key):
        with self._gate:
            self._gate.wait_for(lambda: key not in self._sessions and not self._queued)
            first = not self._sessions
            self._sessions.add(key)
            try:
                yield first
            finally:
                self._sessions.remove(key)
                self._gate.notify_all()

    @contextmanager
    def waiting(self):
        """Only around transport I/O during a recall. No database or state locks may be held here."""
        self._gate.release()
        try:
            yield
        finally:
            self._gate.acquire()

    @contextmanager
    def exclusive(self):
        with self._gate:
            self._queued += 1
            try:
                self._gate.wait_for(lambda: not self._sessions)
                yield
            finally:
                self._queued -= 1
                self._gate.notify_all()

    @contextmanager
    def try_exclusive(self):
        if not self._gate.acquire(blocking=False):
            yield False
            return
        try:
            yield not self._sessions and not self._queued
        finally:
            self._gate.release()
