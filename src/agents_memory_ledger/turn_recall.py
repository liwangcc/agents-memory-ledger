"""A before-turn recall that could not be done as configured says so: silence reads as "nothing is stored"."""
from __future__ import annotations

import threading
import time
from pathlib import Path

from . import client

_LOOKUP = 2.0  # seconds kept for the lookup itself, once the sidecar has loaded
WAITS = ("starting", "timeout", "judge_paused")  # what passes by itself: the recall is late. Any other reason: it failed
OVERDUE = 90.0  # seconds after which a late recall failed too: loading takes 17, a minute right after an install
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
