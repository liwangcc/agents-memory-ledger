"""A deeper look for a person's message that recall gave nothing, made while the agent is at work on it already.

A model that is given nothing takes it that nothing is stored, and does not ask. The search it could ask for is good: with
the user's own words it finds most of what was missed. So the service looks itself. The pool is that search's (wide_recall:
the block, the first word candidates, the closest facts by cosine), and where the message answers the agent, the BEHIND
others closest to that reply and the message in one text: "yes, delete it" says nothing of what. The adapter reads each
fact of it with the whole message, with the message's sentence closest to it, and behind the agent's last reply where
there is one. The one fact that reads best of all is handed over with a tool's result, where it reads at least
judged_recall.BEST. Never two, never the next best in the place of one that was given or taken back before, and nothing
at all for a message that got something.

It must not be felt: it begins when the message has had its answer, asks for at most CHUNK pairs at a time and lets every
other lookup go first in between, and a tool's result takes what is ready and does not wait for the rest.

managed_server.py imports this file by its bare name in an isolated runtime (python -I): the standard library only at the
top. Counted in training/runs/scoop-20261229 and deeper-reply-20261231.
"""
from __future__ import annotations

import hashlib
import logging
import math
import time
from itertools import groupby

logger = logging.getLogger(__name__)

VERSION = 1  # what /health says under "deeper", and what the wrapper asks for
BEHIND = 5  # facts more, by the agent's last reply and the message together
CHUNK = 4  # pairs a request: another message waits for one of them at the most. Eight at once take twice as long, not less a pair
SECONDS = 5.0  # for one request
LASTS = 60.0  # seconds after which a look that is not done is given up
_MOST = 32  # pairs a request may ask for


def mark(content, tags) -> str:
    """What a fact said when it was read: one that says something else by the time it is handed over was not read."""
    return hashlib.sha256(f"{content or ''}\0{tags or ''}".encode("utf-8", "replace")).hexdigest()[:16]


# -- in the sidecar ---------------------------------------------------------------------------------------------------

def health(state: dict, profile) -> dict:
    ready = state.get("judge") is not None and state.get("device") == "cuda" and bool(state.get("judge_adapter_sha256"))
    return {"deeper": VERSION if ready else 0}


def answer(server: dict, asked: dict) -> dict:
    """POST /deeper, by managed_server's own functions (*server*, its globals). {query, sentences, ids, k, min_trust, behind}: the
    facts in *ids*, the *k* closest to the query and BEHIND others, the closest to *behind* (empty or left out: none), each
    with the number of the sentence it is closest to (none: null).
    {read: [[text, [ids]], ...], min_trust}: the strict reading of each of these pairs. Raises ValueError for anything
    else."""
    trust = float(asked["min_trust"])
    if "read" in asked:
        groups = [(str(text), [int(i) for i in ids]) for text, ids in asked["read"]]
        if not 0 < sum(len(ids) for _, ids in groups) <= _MOST:
            raise ValueError("invalid number of pairs")
        facts = {f["fact_id"]: f for f in server["read_facts"](sorted({i for _, ids in groups for i in ids}))
                 if f["trust_score"] >= trust}
        some = [(text, [facts[i] for i in ids if i in facts]) for text, ids in groups]
        with server["LOCK"]:
            read = server["_read_groups"](some)
        return {"facts": [{"fact_id": f["fact_id"], "strict": strict, "mark": mark(f["content"], f["tags"])}
                          for (_, facts_), row in zip(some, read, strict=True) for f, strict in zip(facts_, row, strict=True)]}
    sentences, ids, k = [str(s) for s in asked["sentences"]], [int(i) for i in asked["ids"]], int(asked["k"])
    behind = [str(asked["behind"])] if asked.get("behind") else []
    if len(sentences) > 32 or len(ids) > _MOST or not 0 <= k <= 60:
        raise ValueError("invalid pool")
    facts = server["read_facts"]()
    with server["LOCK"]:
        vectors = server["_vectors"]([str(asked["query"]), *sentences, *behind])
        rows, _ = server["_place"](server["_cosines"](vectors[0], facts, trust), facts, ids, k, 0)
        by_id, pool = {f["fact_id"]: f for f in facts if f["trust_score"] >= trust}, []
        ids = [row["fact_id"] for row in rows if row["fact_id"] in by_id]
        if behind:
            cos = server["_cosines"](vectors[-1], facts, trust)
            ids += sorted(cos.keys() - set(ids), key=lambda i: (-cos[i], i))[:BEHIND]
        for i in ids:
            held = server["current_vector"](by_id[i])
            near = [float(held @ v) for v in vectors[1:len(sentences) + 1]] if held is not None else []
            pool.append([i, near.index(max(near)) if near else None])
    return {"pool": pool}


# -- in the service ---------------------------------------------------------------------------------------------------

def noted(provider, query: str, facts: list, candidates: list, state: dict) -> dict | None:
    """What a deeper look for this turn's message needs, taken down while the message has its lookup: None where the
    message is not a person's, or has nothing to look up, and where that failed: the lookup it is made in does not. *state*:
    what the judge's layout left (back: the facts that a second look took back; pointers: those listed under the block, if
    any: wide_recall lists none under a message)."""
    from . import _orig, wide_recall

    message = getattr(provider._turn, "message", "")
    try:
        if not message or not _orig.embeddings.worth_asking(query, before_turn=False):
            return None
        before = getattr(provider._turn, "before", None)
        return {"query": query, "message": message, "before": before[0] if before else "",
                "not": frozenset([*(state.get("back") or ()), *(f["fact_id"] for f in state.get("pointers") or ())]),
                "ids": list(dict.fromkeys(f["fact_id"] for f in [*facts, *candidates[:wide_recall.LEXICAL]])),
                "k": wide_recall.dense_budget(provider._store.count_facts())}
    except Exception as e:  # noqa: BLE001
        logger.debug("no deeper look (%s)", type(e).__name__)
        return None


def _bar(said: dict) -> float:
    from . import judged_recall

    return judged_recall.BEST.get((said.get("judge_profile"), said.get("judge_adapter_sha256")), math.inf)


def read(provider, look: dict, going) -> list[tuple[int, str]]:
    """The facts that read well enough for *look*, best first, each with its mark. Runs beside everything else and holds no
    lock of the service. *going*() lets the others go first, and says whether to go on. Raises what a request raises."""
    from . import pieces

    ask, ends = provider.transport or provider._request, time.monotonic() + LASTS
    health_ = ask("/health", None, 1.0) if going() else {}
    bar, judge = _bar(health_), health_.get("judge_adapter_sha256")
    if health_.get("deeper") != VERSION or health_.get("device") != "cuda" or bar == math.inf or not going():
        return []
    cut = pieces.split(look["message"])
    cut, trust = cut if len(cut) > 1 else [], provider._sem_min_trust
    behind = f"{look['before']}\n{look['query']}" if look["before"] else ""
    pool = ask("/deeper", {"query": look["query"], "sentences": cut, "ids": look["ids"], "k": look["k"], "min_trust": trust,
                           "behind": behind}, SECONDS)["pool"]
    ids = [i for i, _ in pool]
    pairs = [(look["query"], i) for i in ids]
    pairs += [(behind, i) for i in ids if behind]
    pairs += [(cut[at], i) for i, at in sorted((p for p in pool if p[1] is not None), key=lambda p: p[1])]
    best: dict[int, tuple[float, str]] = {}
    for n in range(0, len(pairs), CHUNK):
        if time.monotonic() > ends or not going():
            return []
        groups = [[text, [i for _, i in some]] for text, some in groupby(pairs[n:n + CHUNK], key=lambda pair: pair[0])]
        got = ask("/deeper", {"read": groups, "min_trust": trust}, SECONDS)
        if got.get("judge_adapter_sha256") != judge:
            return []  # another judge has started since: its readings are on another scale
        for row in got["facts"]:
            if math.isfinite(row["strict"]) and row["strict"] > best.get(row["fact_id"], (-math.inf,))[0]:
                best[row["fact_id"]] = row["strict"], row["mark"]
    good = sorted((i for i in best if best[i][0] >= bar), key=lambda i: (-best[i][0], i))
    return [(i, best[i][1]) for i in good]


def found(provider, look: dict, good: list[tuple[int, str]], key: str, seen) -> list[dict]:
    """The fact of *good* that the session is handed: the best one that recall may show at all. None where that one was
    taken back, listed under the message's block, given or read in the last turns (*seen*), says something else by now, or
    is longer than what the user lets a recall take."""
    from . import acting

    ids = [i for i, _ in good]
    with provider._op_lock:
        turn = provider._turns.get(key, 0)
        facts = {f["fact_id"]: dict(f) for f in provider._store.read(
            "SELECT fact_id, content, tags, trust_score FROM facts WHERE trust_score >= ? AND "
            f"fact_id IN ({','.join('?' * len(ids))})", [provider._sem_min_trust, *ids])} if ids else {}
        for i, was in good:
            if i not in facts or not provider._recallable(facts[i]):
                continue
            if (i in look["not"] or i in seen or mark(facts[i]["content"], facts[i]["tags"]) != was
                    or not provider._not_recent(key, facts[i], turn)
                    or provider._max_tokens and not provider._within_budget([facts[i]], [acting.lines(provider, [facts[i]])])[0]):
                break
            provider._remember(key, facts[i], turn)
            provider._counted([facts[i]])
            return [facts[i]]
    return []
