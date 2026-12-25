"""What the weekly part of the daily review (daily.py) reads: every stored fact with what this machine can tell about
it, so that the agent that puts the memory in order needs no tool and touches nothing. The signs are hints, and the
review's text says so: it is the facts and the user's own words that decide."""
from __future__ import annotations

import datetime
import os
import re
import unicodedata

from . import alike

MOST = 40_000  # characters of facts in one review: some 250 facts of usual length. A larger store takes turns
CLOSE = 0.70  # from which another fact is named as close: under alike.COS, a loose paraphrase measured 0.70
# A path in a fact's text: from a drive, from home, or from the root, which "/compact", "/v1/recall" and a link's end are not.
_PATH = re.compile(r"(?:(?<![A-Za-z0-9_/\\])[A-Za-z]:[\\/]|(?<![A-Za-z0-9_/\\:.~$}>*%-])(?:~|/[\w.-]+)/)"
                   r"(?:(?!:[/~])[^\s\"'`|,;，。；、：！？（）()《》「」【】“”‘’])+")
_OPEN = re.compile(r"[*?<>{}\[\]$%…]|\.{3}|[Yy]{4}|[Xx]{3}|MM-DD|X\.Y")  # from here on a pattern or a placeholder, not a name
_PASSING = {"dev", "media", "proc", "run", "sys", "tmp"}  # what is there comes and goes by itself
_APART = {"mnt", "Volumes", "home", "Users"}  # a disk or a user under these that is not here is another machine's, or a web page


def _gone(path: str) -> bool:
    """Whether nothing is there. What this account may not look at, or no system could name, is not said to be gone."""
    try:
        os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except (OSError, ValueError):
        pass
    return False


def _place(path: str) -> str | None:
    """Where on this computer to look for *path*; None for another system's, or for a disk that is not there now."""
    if path[1:2] == ":":
        root = path[:3] if os.name == "nt" else f"/mnt/{path[0].lower()}"  # WSL has the drives there
        at = path if os.name == "nt" else root + path[2:].replace("\\", "/")
    elif os.name == "nt":
        return None
    else:
        at = os.path.expanduser(path)
        top = at.split("/")[1:3]
        root = "/" + "/".join(top if top[0] in _APART else top[:1])
        if top[0] in _PASSING:
            return None
    return at if os.path.isdir(root) else None


def _cut_wrong(path: str) -> bool:
    """Whether the first part of *path* that is not there may be another name: cut short at a space or a bracket, without its
    extension, or with the sentence run on behind it. A neighbour that it begins with, or that begins with it, says so."""
    while _gone(parent := os.path.dirname(path)) and parent != path:
        path = parent
    part = unicodedata.normalize("NFC", os.path.basename(path)).casefold()
    try:
        names = [unicodedata.normalize("NFC", name).casefold() for name in os.listdir(parent)]
    except (OSError, ValueError):
        return True
    return any(name.startswith(part) and not re.match(r"[a-z0-9_-]", name[len(part):])
               or part.startswith(name) and not re.match(r"[a-z0-9]|[._-]+(?![^\x00-\x7f]|[._-])", part[len(name):]) for name in names)


def missing(text: str) -> list[str]:
    """The paths *text* names that are not on this computer, each once. In doubt none is named: a fact is up for removal
    sooner with such a sign than without."""
    found = {}
    for path in _PATH.findall(text):
        if cut := _OPEN.search(path):
            path = path[:max(path.rfind("/", 0, cut.start()), path.rfind("\\", 0, cut.start())) + 1]
        path = re.sub(r"(?::\d+(?:[:-]\d+)*|#L\d+(?:-L?\d+)?)$", "", path.rstrip(".:!" if path[1:2] == ":" else ".:!\\"))
        at = _place(path)
        if at and _gone(at) and not _cut_wrong(at.rstrip("/\\")):
            found[path] = None
    return list(found)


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
        if fact["document"] and _gone(fact["document"]):
            mine.append("its document is gone")
        mine += [f"not on this computer: {path}" for path in missing(fact["content"])]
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
