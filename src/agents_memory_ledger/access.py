"""Serialize engine work, allowing different sessions to overlap their sidecar waits."""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager


class EngineAccess:
    """One thread runs local engine code. A waiting recall keeps its session and excludes tools and shutdown.

    The first recall in an overlapping group synchronizes mapped files. No member may import a file change
    while another member has an unfinished selection based on the previous revision.
    """

    def __init__(self):
        self._gate = threading.Condition()
        self._sessions, self._spare = set(), set()  # _spare: those of them that try_recall let in
        self._queued = 0
        self._answered = 0.0  # when the last recall was over

    @contextmanager
    def recall(self, key):
        with self._gate:
            self._gate.wait_for(lambda: key not in self._sessions and not self._queued)
            first = self._sessions <= self._spare
            self._sessions.add(key)
            try:
                yield first
            finally:
                self._sessions.remove(key)
                self._answered = time.monotonic()
                self._gate.notify_all()

    @contextmanager
    def try_recall(self, key, seconds):
        """As recall, for a lookup that can be left out: whether the engine was there for it within *seconds*. It looks at
        no files, so a recall that comes meanwhile does."""
        ends = time.monotonic() + seconds
        if not self._gate.acquire(timeout=max(0.0, seconds)):
            yield False
            return
        try:
            if not self._gate.wait_for(lambda: key not in self._sessions and not self._queued, max(0.0, ends - time.monotonic())):
                yield False
                return
            self._sessions.add(key), self._spare.add(key)
            try:
                yield True
            finally:
                self._sessions.remove(key), self._spare.remove(key)
                self._gate.notify_all()
        finally:
            self._gate.release()

    def quiet(self, seconds, still=0.0):
        """Whether no recall and no tool is at work, and no recall was in the last *still* seconds, now or within *seconds*:
        for what lets all of them go first."""
        ends = time.monotonic() + seconds
        with self._gate:
            while self._gate.wait_for(lambda: not self._sessions and not self._queued, max(0.0, ends - time.monotonic())):
                now = time.monotonic()
                if (until := self._answered + still) <= now:
                    return True
                if until > ends:
                    return False
                self._gate.wait(until - now)
            return False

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
