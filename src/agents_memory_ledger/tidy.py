"""What the weekly part of the daily review (daily.py) reads: every stored fact with what this machine can tell about
it, so that the agent that puts the memory in order needs no tool and touches nothing. The signs are hints, and the
review's text says so: it is the facts and the user's own words that decide."""
from __future__ import annotations

import datetime
import re
from pathlib import Path

from . import alike

MOST = 40_000  # characters of facts in one review: some 250 facts of usual length. A larger store takes turns
CLOSE = 0.70  # from which another fact is named as close: under alike.COS, a loose paraphrase measured 0.70
_PATH = re.compile(r"(?<![\w/\\])[A-Za-z]:[\\/][^\s\"'`<>|*?，。；、：（）()“”]+")


def signs(memory, facts: list[dict]) -> dict[int, list[str]]:
    """{fact id: what was found out about it}."""
    known = {fact["fact_id"] for fact in facts}
    found: dict[int, list[str]] = {}
    with memory.engine_turn():
        candidates = memory.provider._retriever.review(limit=len(facts) or 1)
    for one in candidates:  # low trust, never recalled, an inference nobody confirmed, a near duplicate
        found.setdefault(one["fact_id"], []).append(one["reason"])
    for fact in facts:
        mine = found.setdefault(fact["fact_id"], [])
        if len(fact["content"]) > memory.longest:
            mine.append(f"{len(fact['content'])} characters: over the {memory.longest} a recall shows whole")
        if fact["document"] and not Path(fact["document"]).exists():
            mine.append("its document is gone")
        mine += [f"not on this computer: {path}" for path in dict.fromkeys(_PATH.findall(fact["content"]))
                 if not Path(path).exists()]
        if memory.provider.semantic_on:
            close = [other for other in alike.near(memory.provider, [fact["content"]], memory.engine_turn, CLOSE)
                     if other != fact["fact_id"] and other in known]
            mine += [f"close to {', '.join(f'#{other}' for other in close)}"] if close else []
    return {fact: said for fact, said in found.items() if said}


def digest(memory, week: int | None = None) -> dict:
    """The facts for one review: all of them, or in a large store those with a sign first and then a turn of the
    others, another one each *week*."""
    facts = memory.facts()
    found = signs(memory, facts)
    rest = [fact for fact in facts if fact["fact_id"] not in found]
    week = datetime.date.today().toordinal() // 7 if week is None else week
    if rest:
        average = sum(len(fact["content"]) for fact in rest) // len(rest) + 1
        start = week * (MOST // average) % len(rest) if sum(len(fact["content"]) for fact in facts) > MOST else 0
        rest = rest[start:] + rest[:start]
    shown, size = [], 0
    for fact in [fact for fact in facts if fact["fact_id"] in found] + rest:
        size += len(fact["content"])
        if size > MOST:
            break
        shown.append({"fact_id": fact["fact_id"], "title": fact["title"], "content": fact["content"],
                      "keywords": fact["keywords"], "since": fact["since"], **({"signs": found[fact["fact_id"]]} if fact["fact_id"] in found else {})})
    shown.sort(key=lambda fact: fact["fact_id"])
    return {"facts": shown, **({"facts_left_for_later": len(facts) - len(shown)} if len(shown) < len(facts) else {})}
