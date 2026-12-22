"""A before-turn recall that could not be done as configured says so: silence reads as "nothing is stored"."""
from __future__ import annotations

import time
from pathlib import Path

from . import client
from .config import load

_LOOKUP = 2.0  # seconds kept for the lookup itself, once the sidecar has loaded
# degraded_reason: what the model is told, what the person is
_WHY = {"starting": ("its model is still loading", "模型还在加载"),
        "timeout": ("it did not answer in time", "精排超时"),
        "judge_paused": ("it failed a moment ago and is being left to recover", "精排刚出过错，正在恢复"),
        "error": ("the lookup failed", "查找出错，见服务日志"),
        "service": ("the memory service did not answer in time", "记忆服务没有及时应答")}
_BROKEN = ("it is not running, which waiting will not mend: tell the user to run `agents-memory-ledger doctor`",
           "精排没有运行，请运行 agents-memory-ledger doctor 查原因")


def told(reason: str, language: str, explicit: bool = False) -> tuple[str, str]:
    """(what the model reads, the line for the person) when the reranker did not check a recall, for *reason*."""
    model, person = _WHY.get(reason, _BROKEN)
    if explicit:
        return (f"[Memory] The reranker did not check this search ({model}): what it gives only shares words with it, "
                "may be about something else, and may lack a fact that says it in other words."), ""
    return (f"[Memory] Automatic recall was skipped for this message ({model}). This does not mean that nothing is "
            "stored: call the recall tool if the reply may need it.",
            f"记忆：这条没有自动召回（{person}）" if language == "zh" else f"Memory: automatic recall skipped ({model})")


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
        language = load(data_dir).values["approvals"]["language"]
    except Exception:  # noqa: BLE001 - settings the service cannot start with either
        language = "en"
    context, indicator = told("service", language)
    return {"context": context, "indicator": indicator}
