"""A before-turn recall that could not be done as configured says so: silence reads as "nothing is stored"."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from pathlib import Path

from . import client

_LOOKUP = 2.0  # seconds kept for the lookup itself, once the sidecar has loaded
WAITS = ("starting", "timeout", "judge_paused")  # what passes by itself: the recall is late. Any other reason: it failed
OVERDUE = 90.0  # seconds after which a late recall failed too: loading takes 17, a minute right after an install
STILL = 0.5  # seconds without a message before a deeper look goes on: where they come one after another, all of them go first
LASTS = 24 * 3600.0  # seconds after which what a session said is forgotten, though it said nothing since
# degraded_reason: what the model is told, what the person is
_WHY = {"starting": ("its model is still loading", "模型还在加载"),
        "timeout": ("it did not answer in time", "精排超时"),
        "judge_paused": ("it failed a moment ago and is being left to recover", "精排刚出过错，正在恢复"),
        "error": ("the lookup failed", "查找出错，见服务日志"),
        "service": ("the memory service did not answer in time", "记忆服务没有及时应答")}
_BROKEN = ("it is not running, which waiting will not mend: tell the user to run `agents-memory-ledger doctor`",
           "精排没有运行，请运行 agents-memory-ledger doctor 查原因")


def told(reason: str, language: str, explicit: bool = False, late: bool = False) -> tuple[str, str]:
    """(what the model reads, the line for the person) when the reranker did not check a recall, for *reason*. *late*:
    it is looked up again after the turn's tools (Late)."""
    model, person = _WHY.get(reason, _BROKEN)
    if late:
        return (f"[Memory] The recall for this message is not ready yet ({model}). What it finds is added after a later "
                "tool call of this turn. If the reply needs it sooner, call the recall tool.",
                f"记忆：这条召回还没好（{person}），好了随工具结果补上" if language == "zh" else
                f"Memory: recall not ready yet ({model}), it follows with a tool's result")
    if explicit:
        return (f"[Memory] The reranker did not check this search ({model}): what it gives only shares words with it, "
                "may be about something else, and may lack a fact that says it in other words."), ""
    return (f"[Memory] Automatic recall was skipped for this message ({model}). This does not mean that nothing is "
            "stored: call the recall tool if the reply may need it.",
            f"记忆：这条没有自动召回（{person}）" if language == "zh" else f"Memory: automatic recall skipped ({model})")


def beside(found: dict) -> str:
    """What the model reads with a tool's result, when what it was given brought facts its message had not."""
    return f"[Memory] These stored facts bear on the step you just took; if it went against one, put it right:\n\n{found['context']}" if found["context"] else ""


def looked_deeper(found: dict) -> str:
    """What the model reads with a tool's result, when a deeper look brought the message that got nothing a fact."""
    return ("[Memory] A deeper look for the user's message brought this stored fact, which was not given before your turn. "
            f"If it bears on what you are doing, go by it:\n\n{found['context']}") if found["context"] else ""


def arrived(found: dict, language: str) -> str:
    """What the model reads when a late recall is done, or has failed for good."""
    if found["stages"]["judge"] == "failed" or found["degraded_reason"] == "error":
        return told("overdue" if found["degraded_reason"] in WAITS else found["degraded_reason"], language)[0]
    return "[Memory] The recall for this message is ready" + (
        f":\n\n{found['context']}" if found["context"] else ": nothing stored bears on it.")


class Late:
    """The messages whose recall was not ready when their turn had to begin: one per session, the latest. The hosts ask
    after each tool what changed (/v1/updates), and the first to ask once the reranker is up has the lookup made then:
    nothing is looked up that cannot be delivered, nor twice. The text is held in this process alone, until then."""

    def __init__(self):
        self._held, self._lock = {}, threading.Lock()

    def hold(self, key: tuple, prompt: str) -> None:
        now = time.monotonic()
        with self._lock:  # turns that ran no tool leave theirs behind
            self._held = {k: v for k, v in self._held.items() if now - v[1] < OVERDUE}
            self._held[key] = prompt, now

    def drop(self, key: tuple) -> None:
        with self._lock:
            self._held.pop(key, None)

    def expire(self, now: float) -> None:
        with self._lock:
            self._held = {k: v for k, v in self._held.items() if now - v[1] < LASTS}

    def look(self, key: tuple, loading: bool, recall) -> dict | None:
        """*recall*(prompt)'s answer, for the message held for *key*. None: none is held, or it is not ready yet."""
        with self._lock:
            held = self._held.get(key)
            if held is None or (loading and time.monotonic() - held[1] < OVERDUE):
                return None
            del self._held[key]  # one tool of several run at once makes the lookup
        found = recall(held[0])
        if found.get("refused") or (found["degraded_reason"] in WAITS and time.monotonic() - held[1] < OVERDUE):
            with self._lock:
                self._held.setdefault(key, held)
            return None
        return found


class Replies:
    """What the agent said last in a session, told by its host's hook as the turn ends, until the session's next message
    takes it: that one may mean nothing alone ("the second one then"). One per session, in this process alone, a day
    at most. With it the turns the session's last messages opened: the end of one that a later message has followed comes
    late, and is not the last. That of a turn never heard of is: Codex opens turns of its own (to go on with a goal, for
    another agent's mail), and no message comes with them."""

    SESSIONS, TURNS = 256, 8

    def __init__(self):
        # session: what is kept of the reply, how far all of it was after a password, since when; and its messages' turns, since when
        self._held, self._turns, self._lock = OrderedDict(), OrderedDict(), threading.Lock()

    def hold(self, key: tuple, reply: str, turn: str = "", wanted: int = 0) -> bool:
        """Whether *reply*, what is kept of the end of *turn*, is held. An empty one leaves none: the older is no longer the
        last. *wanted*: how far the whole of it may be after a password (Memory.wants_password)."""
        with self._lock:
            if turn in self._turns.get(key, ((),))[0][:-1]:
                return False
            self._keep(self._held, key, (reply, wanted) if reply or wanted else ())
            return bool(reply)

    def take(self, key: tuple, turn: str = "") -> tuple[str, int]:
        """The reply that the message opening *turn* answers, and how far it may be after a password."""
        with self._lock:
            reply, wanted = self._held.pop(key, ("", 0))[:2]
            if turn:
                known = self._turns.get(key, ((),))[0]
                self._keep(self._turns, key, ((*(t for t in known if t != turn), turn)[-self.TURNS:],))
            return reply, wanted

    def _keep(self, table: OrderedDict, key: tuple, what: tuple) -> None:
        table.pop(key, None)
        if what:
            table[key] = *what, time.monotonic()
            if len(table) > self.SESSIONS:
                table.popitem(last=False)

    def expire(self, now: float) -> None:
        with self._lock:
            for table in (self._held, self._turns):
                while table and now - next(iter(table.values()))[-1] >= LASTS:
                    table.popitem(last=False)


class Acting:
    """The message a session's turn is about, while the agent acts on it: what its first tools are given is looked up with it
    (engine/semantic/acting.py). In this process alone, a day at most."""

    SESSIONS = 256

    def __init__(self, acts: int, most: int):
        self._acts, self._most = acts, most
        # session: message, lookups left (for a tool that changes files, and for any other), facts left, last tool, since when
        self._held, self._lock = OrderedDict(), threading.Lock()

    def begin(self, key: str, message: str) -> None:
        """A new message; an empty one, or one not to be read, leaves the turn without."""
        with self._lock:
            self._held.pop(key, None)
            if message.strip():
                self._held[key] = [message, {True: self._acts, False: self._acts}, self._most, "", time.monotonic()]
                if len(self._held) > self.SESSIONS:
                    self._held.popitem(last=False)

    def next(self, key: str, act: str, changes: bool = False) -> tuple[str, int]:
        """The message *act* is to be looked up with, and how many facts it may bring; ("", 0) once the turn has had its share:
        so many tools, and as many more that change files (*changes*), which may come after a long look around."""
        with self._lock:
            held = self._held.get(key)
            return (held[0], held[2]) if held and held[1][changes] > 0 and held[2] > 0 and held[3] != act else ("", 0)

    def asked(self, key: str, message: str, act: str, changes: bool = False, count: int = 0) -> None:
        """*act* was looked up with *message*, and brought *count* facts."""
        with self._lock:
            held = self._held.get(key)
            if held and held[0] == message:  # no other came meanwhile
                held[1][changes] -= 1
                held[2] -= count
                held[3] = act

    def expire(self, now: float) -> None:
        with self._lock:
            while self._held and now - next(iter(self._held.values()))[4] >= LASTS:
                self._held.popitem(last=False)


class Deeper:
    """The messages that recall gave nothing, looked up again more deeply (engine/semantic/deeper.py) while their agents work:
    one per session, the latest, until a tool of its turn takes what was found or a newer message comes. One thread reads
    for all of them, the newest first, and is there only while there is something to read. In this process alone."""

    SESSIONS = 64

    def __init__(self, read, quiet):
        """*read*(look, going): the good facts, best first. *quiet*(seconds, still): whether nobody else is at work by then, nor
        was with a message for *still* seconds."""
        self._read, self._quiet = read, quiet
        # session: what to look up, the good facts (None: not read yet), since when
        self._held, self._lock, self._thread, self._closed = OrderedDict(), threading.Lock(), None, False

    def opens(self, key: str) -> list:
        """A new message has come, and what was held for the one before is over. For begin(), once it has had its answer."""
        held = [None, [], time.monotonic()]
        with self._lock:
            self._held.pop(key, None)
            self._held[key] = held
            if len(self._held) > self.SESSIONS:
                self._held.popitem(last=False)
        return held

    def begin(self, key: str, held: list, look: dict | None) -> None:
        """Read *look* for the message that opens() gave *held* for, unless another came since; None: it needs no look."""
        with self._lock:
            if self._held.get(key) is not held:
                return
            if look is None or self._closed:
                del self._held[key]
                return
            held[:2] = look, None
            if self._thread is None:
                self._thread = threading.Thread(target=self._work, name="deeper-look", daemon=True)
                try:
                    self._thread.start()
                except RuntimeError:  # no more threads to be had: the turn goes on as it is
                    self._thread = None
                    del self._held[key]

    def drop(self, key: str) -> None:
        """The person's last message is over, and nothing takes its place."""
        with self._lock:
            self._held.pop(key, None)

    def ready(self, key: str) -> bool:
        with self._lock:
            return bool((self._held.get(key) or (None, None))[1])

    def take(self, key: str) -> tuple[dict, list] | None:
        """What to look up and the good facts, once; None while they are not read, and where there are none."""
        with self._lock:
            return tuple(self._held.pop(key)[:2]) if (self._held.get(key) or (None, None))[1] else None

    def expire(self, now: float) -> None:
        with self._lock:
            self._held = OrderedDict((k, v) for k, v in self._held.items() if now - v[2] < LASTS)

    def close(self) -> None:
        with self._lock:
            self._closed, thread = True, self._thread
            self._held.clear()
        if thread:
            thread.join(1.0)  # it ends by itself before its next request

    def _wanted(self, key: str, held: list) -> bool:
        with self._lock:
            return self._held.get(key) is held

    def _work(self) -> None:
        while True:
            with self._lock:
                key, held = next(((k, v) for k, v in reversed(self._held.items()) if v[1] is None), (None, None))
                if held is None:
                    self._thread = None
                    return
            try:
                good = self._read(held[0], lambda: self._wanted(key, held) and self._quiet(OVERDUE, STILL) and self._wanted(key, held))
            except Exception as e:  # noqa: BLE001 - the turn goes on as it is
                import logging  # not at the top: a host's hook loads this module, and is to start quickly

                from . import lifecycle
                logging.getLogger(__name__).debug("no deeper look (%s)", lifecycle.failed(e))
                good = []
            with self._lock:
                held[1] = good
                if not good and self._held.get(key) is held:
                    del self._held[key]


def ask(data_dir: Path, body: dict, agent: str, seconds: float) -> dict:
    """The service's answer to a host's hook within *seconds*, all that the hook may take: starting the service, the
    sidecar's loading and the lookup."""
    ends = time.monotonic() + seconds
    try:
        service = client.ensure(data_dir, wait=seconds - _LOOKUP)
        left = ends - time.monotonic()
        status, found = client.call(service, "POST", "/v1/recall", {**body, "wait": max(0.0, left - _LOOKUP)},
                                    agent=agent, timeout=max(left, 0.1))
        if status == 200:
            return found
    except (client.Unavailable, OSError, ValueError):
        pass
    if body["source"] == "background":
        return {}
    try:
        from .config import load  # the settings are read here alone: loading their module takes a hook longer than asking

        language = load(data_dir).values["approvals"]["language"]
    except Exception:  # noqa: BLE001 - settings the service cannot start with either
        language = "en"
    context, indicator = told("service", language)
    return {"context": context, "indicator": indicator}
