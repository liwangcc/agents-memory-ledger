"""Judged recall: from the sidecar's /judge answer, which facts a turn shows in full and which it only lists.

Three readings of a (message, fact) pair that fail in different places are combined into one probability:
  strict   the cross-encoder's yes-minus-no logit that the note is needed for the message (it reads both texts)
  words    the base's word stream admitted the fact
  closest  the fact is the closest of the store by cosine
A fact the present recall would show (the base's block, or the sidecar's closest fact at tau) stays from KEEP;
any other candidate is added from ADD when the message is worth asking about and the base's own checks pass.

The pointers are the near misses of that one reading: facts the judge read and did not show, whose strict logit
reaches POINTER_STRICT and whose cosine reaches POINTER_COS, the best POINTERS of them by the logit. A fact the judge
did not read is not listed, and none is listed for being close by cosine alone. A strong match for one fact does not
rule out other facts the same task needs.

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
# Until 2026-12-12 the two closest by cosine were listed whatever the judge found, after a second (generic) reading.
# On J-dev (recall-lora's archived scores; not yet judged on J-H) the four closest by cosine put pointers on 98 of
# the 123 messages that need no fact and listed 21 of the 22 targets not shown. A floor of -3.5: 10 of 123, 11 of
# 22, in 84 lines; -1.0: 1 of 123, 7 of 22, in 22 lines.
POINTERS, POINTER_STRICT, POINTER_COS = 2, -1.0, 0.40  # how many; the floors of the strict logit and of cosine
TOP_K = 10  # how many of the closest facts /judge returns beside the base's block; its judge reads the first few
MAX_QUERY_CHARS = 500  # a longer message is not judged: the pair would be read by its first lines


def probability(strict: float, words: bool, closest: bool) -> float:
    return 1.0 / (1.0 + math.exp(-(_STRICT * strict + _WORDS * words + _CLOSEST * closest + _BIAS)))


def decide(facts: list, base: list, words: set, ask: bool, tau: float, cap: int, addable) -> tuple[list, list]:
    """(fact ids shown in full, best first; fact ids listed as pointers).

    *facts*: /judge rows (fact_id, cos, rank; strict where the judge read the fact)
    of the base's block and the closest facts, in that order; *base*: the block's ids; *words*: the ids the word stream admitted; *ask*: the
    message is worth a semantic look; *addable(fact_id)*: the base's checks for a fact it did not show (asked only
    when needed)."""
    block, room = set(base), len(base) < cap
    shown = []
    for f in facts:
        # The sidecar's judge reads the block and the closest few (managed_server.JUDGE_NEAREST): the other close
        # facts are neither shown nor listed.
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
    near = [f for f in facts if f["fact_id"] not in ids and f.get("strict", -math.inf) >= POINTER_STRICT
            and (f.get("cos") or -1.0) >= POINTER_COS]
    return ids, [f["fact_id"] for f in sorted(near, key=lambda f: -f["strict"])[:POINTERS]]
