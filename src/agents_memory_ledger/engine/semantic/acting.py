"""What the agent does first with a message, for the facts the message alone does not bring: "add that table while you are
at it" says nothing of how tables are named here, and the CREATE TABLE the agent writes does.

After a tool has run, its host says which and what it was given (client.doing). The judge reads that behind the message,
as it reads a message behind a reply, for the facts closest to it, and what it is sure enough of joins the turn: MOST of
them, over the turn's first ACTS tools and the first ACTS that change files. What the session was given already is not
read again, and what the message found alone stays as it was.
"""
from __future__ import annotations

import logging
import math
import re
import time

from agents_memory_ledger import lifecycle
from agents_memory_ledger.engine.holographic import _one_line

from . import chosen, judged_recall, said_before

logger = logging.getLogger(__name__)

# (judge profile, adapter SHA-256) -> the logit a fact read behind the message and the act needs. Any other judge: not measured, not asked.
BAR = {("instinct-2b-int8", "3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2"): 0.0,
    ("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4"): -0.25,
    ("instinct-4b-int4", "e52497cb8986e54be885cf4b355c2ca9c535a8349f8c9f7246495430d95b91eb"): -math.inf}  # by what it answers: chosen.py
CLOSEST, MOST, ACTS = 3, 2, 3
SECONDS = 1.0  # a tool's result waits for this at most, the wait for the engine among it
LONGER = {"instinct-4b-int4": 3.0}  # by judge profile: on a laptop's RTX 4060 the 4B takes .85 s; the user waits up to 3
REST = 12.0  # seconds without any once one failed
# A credential as only a command holds one: "mysql -phunter2", "curl -u me:hunter2", "https://me:hunter2@host", "--password hunter2"
_HANDS_OVER = re.compile(r"\b(?:mysql|mariadb)[\w.-]*(?:\s(?:[^\n|;]|\\\n){0,200}?)?\s(?-i:-p)\S|\bsshpass\b|://[^\s/:@]{1,80}:[^\s/@]{1,200}@"
                         r"|\s(?:-u|--user)[ =]?(?!\+|\d+:\d+(?!\S))[^\s:/]{1,80}:[^\s/]|\bredis-cli\b[^\n|;]{0,200}?\s-a\s*\S"
                         r"|\b(?:docker\s+login|mongo\w*)\b[^\n|;]{0,200}?\s-p\s*(?!\d+:\d)\S"
                         r"|\s--?(?:pass(?:word|wd)?|pwd|token|secret|api[-_]?key)(?:[ =]\S|-stdin)", re.IGNORECASE)


def _judge(health: dict) -> tuple:
    return health.get("judge_profile"), health.get("judge_adapter_sha256")


def wanted(provider) -> bool:
    """Whether anything can come of hearing what the agent does: the judge is on, and measured, or not seen yet."""
    return bool(provider.semantic_on and provider.judge_on and (not provider._judge_health or _judge(provider._judge_health) in BAR))


def private(act: str) -> bool:
    """Whether a tool was given a credential in a way that only commands have."""
    return bool(_HANDS_OVER.search(act))


def limit(provider) -> float:
    """How long a tool's result may wait, in seconds, by the judge last seen."""
    return LONGER.get((provider._judge_health or {}).get("judge_profile"), SECONDS)


def ready(provider) -> bool:
    """Whether anything can come of a lookup now: the judge has time to spare, too."""
    return wanted(provider) and time.monotonic() >= max(provider._judge_paused, provider._judge_slow, provider._no_act)


def _facts(provider, ids: list) -> dict:
    """The facts with these *ids*, by number. Under _op_lock."""
    return {f["fact_id"]: dict(f) for f in provider._store.read(
        f"SELECT fact_id, content, tags, trust_score FROM facts WHERE fact_id IN ({','.join('?' * len(ids))})", ids)} if ids else {}


def found(provider, message: str, act: str, seen, seconds: float, whole: tuple | None = None,
          held: bool = False) -> list[tuple[int, bool]] | None:
    """What *act* brings beside the facts *seen*, within *seconds*: their numbers, best first, and whether the judge is sure
    enough to be heard over the name check (given). None after a failure, for the message has had its answer: an empty
    list; None: nothing was asked of the judge."""
    started = time.monotonic()
    if not ready(provider) or seconds < .15:
        return None
    health = provider._judge_status()
    if not health.get("ok"):  # gone, or still loading: not every tool is to wait for as much again
        provider._no_act = time.monotonic() + REST
        return None
    seconds -= time.monotonic() - started
    if _judge(health) not in BAR or not said_before.asked("said", health) or seconds < .15:
        return None
    try:
        answer = provider._sidecar("/judge", {
            "query": said_before.plain(act), "ids": [], "k": 0, "min_trust": provider._sem_min_trust, "before": said_before.plain(message),
            "nearer": -2.0, "behind": CLOSEST, "closest_alone": True, "seen": sorted(seen),
            **chosen.step(health, *(whole or ("", message, ())), held, seen)}, seconds)
        judge = _judge(answer if "judge_adapter_sha256" in answer else health)  # another may have started since
        bar, sure = BAR.get(judge, math.inf), judged_recall.OVER_NAMES.get(judge, math.inf)
        rows = answer["chosen"] if "bars" in answer else answer.get("after")
        read = {row["fact_id"]: row["strict"] for row in rows or () if math.isfinite(row["strict"]) and row["strict"] >= bar}
        best = sorted(read, key=lambda i: -read[i])
        if read and "bars" in answer:
            with provider._op_lock:
                facts = _facts(provider, best)
            best = chosen.given(answer, lambda i: i in facts and provider._recallable(facts[i]))
        return [(i, read[i] >= sure) for i in best]
    except Exception as e:  # noqa: BLE001 - the turn goes on with what its message brought
        if seconds > limit(provider) / 2 and not chosen.unread(e):  # the engine kept it waiting otherwise, not the judge
            provider._no_act = time.monotonic() + REST
        logger.debug("holographic-semantic: nothing for what the agent does (%s)", lifecycle.failed(e))
        return []


def given(provider, message: str, read: list[tuple[int, bool]], key: str, seen, most: int) -> list[dict]:
    """Those of the facts *read* (found) that the session is handed now, *most* at most. Only now do they count as given."""
    try:
        with provider._op_lock:
            turn, facts = provider._turns.get(key, 0), _facts(provider, [i for i, _ in read])
            good = [facts[i] for i, sure in dict(read).items() if i in facts and i not in seen
                    and provider._recallable(facts[i]) and provider._not_recent(key, facts[i], turn)
                    and (sure or provider._retriever.names_fit(message, facts[i]))][:most]  # an act is full of names
            for f in good:
                provider._remember(key, f, turn)
            provider._counted(good)
        return good
    except Exception as e:  # noqa: BLE001 - as found's
        logger.debug("holographic-semantic: nothing for what the agent does (%s)", lifecycle.failed(e))
        return []


def lines(provider, facts: list[dict]) -> str:
    """*facts* as the base writes them before a turn."""
    origins = provider._store.origins([f["fact_id"] for f in facts]) if facts else {}
    return "\n".join(f"- #{f['fact_id']} [{f['trust_score']:.1f}] {_one_line(f['content'] or '')}"
                     + (" (inferred)" if (origins.get(f["fact_id"]) or {}).get("origin") == "inferred" else "") for f in facts)
