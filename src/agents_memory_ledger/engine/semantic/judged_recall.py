"""Judged recall: from the sidecar's /judge answer, which facts a turn shows in full and which it only lists.

Three readings of a (message, fact) pair that fail in different places are combined into one probability:
  strict   the cross-encoder's yes-minus-no logit that the note is needed for the message (it reads both texts)
  words    the base's word stream admitted the fact
  closest  the fact is the closest of the store by cosine
A fact the present recall would show (the base's block, or the sidecar's closest fact at tau) stays from KEEP;
any other candidate is added from ADD when the message is worth asking about and the base's own checks pass.

The pointers come from the RECHECK closest facts not shown: the judge looks at them once more in its generic
reading (it ranks a convention a task needs without asking for it), and the best of them by it are listed, then the
closest by cosine (it catches what both readings reject). Without that look (no CUDA, or it failed) they are the
closest by cosine. A strong match for one fact does not rule out other facts the same task needs.

Every constant was measured with BGE-M3 and Qwen3-Reranker-0.6B on the official probe sets
(memory/recall-race/round2: fitted on its dev pool, judged once on the held-out pool). Another embedding model
keeps the judge's readings but changes what "closest at tau" admits; another judge model needs a new fit.
"""
from __future__ import annotations

import math

_STRICT, _WORDS, _CLOSEST, _BIAS = 0.5502, 0.5578, 2.3547, -2.1772  # round2/model.json
# KEEP was 0.03: a fact sharing one name with a message stayed though the judge found it off it. The word stream
# already counts in the probability (words); on J-dev, KEEP = ADD cut the noise rows from 32 to 11 (docs/SAVING-SCOPE.md)
ADD, KEEP = 0.2, 0.2
POINTER_JUDGE, POINTER_COS = (2, -5.0), (2, 0.40)  # (how many, the floor) by the generic reading, then by cosine
RECHECK = 4  # how many of the closest facts not shown the generic reading looks at
TOP_K = 10  # how many of the closest facts /judge returns beside the base's block; its judge reads the first few
MAX_QUERY_CHARS = 500  # a longer message is not judged: the pair would be read by its first lines


def probability(strict: float, words: bool, closest: bool) -> float:
    return 1.0 / (1.0 + math.exp(-(_STRICT * strict + _WORDS * words + _CLOSEST * closest + _BIAS)))


def decide(facts: list, base: list, words: set, ask: bool, tau: float, cap: int, addable,
           generic=None) -> tuple[list, list]:
    """(fact ids shown in full, best first; fact ids listed as pointers).

    *facts*: /judge rows (fact_id, cos, rank; strict where the judge read the fact)
    of the base's block and the closest facts, in that order; *base*: the block's ids; *words*: the ids the word stream admitted; *ask*: the
    message is worth a semantic look; *addable(fact_id)*: the base's checks for a fact it did not show (asked only
    when needed); *generic(fact_ids)*: the generic reading of those facts, {fact_id: logit}, or None without it."""
    block, room = set(base), len(base) < cap
    shown = []
    for f in facts:
        # The sidecar's judge reads the block and the closest few (managed_server.JUDGE_NEAREST): the other close
        # facts are pointers at most.
        if "strict" not in f and f["fact_id"] not in block:
            continue
        p = probability(f["strict"], f["fact_id"] in words, f.get("rank") == 0)
        if f["fact_id"] in block:
            keep = p >= KEEP
        else:
            today = room and f.get("rank") == 0 and (f.get("cos") or 0.0) >= tau  # what recall appends unjudged
            keep = ask and (p >= ADD or (today and p >= KEEP)) and addable(f["fact_id"])
        if keep:
            shown.append((p, f["fact_id"]))
    shown.sort(key=lambda item: -item[0])
    del shown[cap:]
    ids = [fact_id for _, fact_id in shown]
    if not ask:
        return ids, []
    rest = [f for f in facts if f["fact_id"] not in ids]
    close = [f for f in sorted(rest, key=lambda f: -(f.get("cos") or -1.0)) if (f.get("cos") or -1.0) >= POINTER_COS[1]]
    pool = close[:RECHECK]
    seen = (generic([f["fact_id"] for f in pool]) if generic and pool else None) or {}
    if not seen:
        return ids, [f["fact_id"] for f in close[:POINTER_JUDGE[0] + POINTER_COS[0]]]
    listed = [f for f in sorted(pool, key=lambda f: -seen.get(f["fact_id"], -math.inf))
              if seen.get(f["fact_id"], -math.inf) >= POINTER_JUDGE[1]][:POINTER_JUDGE[0]]
    return ids, [f["fact_id"] for f in listed + [f for f in pool if f not in listed][:POINTER_COS[0]]]
