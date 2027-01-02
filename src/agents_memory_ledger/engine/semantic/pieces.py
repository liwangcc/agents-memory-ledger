"""A message of several sentences, looked up sentence by sentence beside the whole of it.

The judge reads a long message as being about everything in it: the best fact's lead over the second falls from nine
logits to under one, and nothing reaches the threshold; past MAX_QUERY_CHARS the middle is not read at all. So each
sentence is compared with the store by cosine, which is cheap, and the judge reads only the PAIRS closest (sentence,
fact) pairs: what a turn costs does not grow with the message. The whole keeps its own reading and threshold; a
sentence has less around it, and needs a higher one.

A question often takes two sentences, what it is about and what is asked, and neither half reads as needing the fact;
the second may be too short for a lookup of its own ("几点出发？"). So each two in a row are looked up as one text too,
for the JOINED_PAIRS facts closest to any two: by the mean of their vectors. Beside the sentences, never instead.

Measured 2026-12-22 on 80 unseen groups of questions with chatter around them (training/runs/prompt-noise-20261221):
right facts given 186 -> 221 of 400, near misses given wrongly 87 -> 90 of 400, questions asked alone unchanged.
With 32 sentences for 8, on 80 more groups longer than 500 characters: 24 -> 32 right, 10 -> 11 wrong, same time.
"""
from __future__ import annotations

import logging
import math
import re
from itertools import pairwise

from agents_memory_ledger import lifecycle, user_input

from . import judged_recall

logger = logging.getLogger(__name__)

# (judge profile, adapter SHA-256) -> the probability a sentence's reading needs. Any other judge: not measured, not asked.
CUT = {("instinct-2b-int8", "3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2"): .40,
    ("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4"): 0.3819,
    ("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4 long"): 0.1773,
    ("instinct-4b-int4", "e52497cb8986e54be885cf4b355c2ca9c535a8349f8c9f7246495430d95b91eb"): math.inf}  # looked up for its pool alone: chosen.py
PAIRS = 5  # all the pairs instead of 5 gave 225 of 400 for 221, at about ten times the reading
# Two in a row: how many facts, each read once with the two it is closest to, and the probability that needs. On four
# sets of long messages 3 bring 27 more right facts, 5 bring 31 and 8 bring 34, at about 25 ms each on a laptop's 4060;
# from .40 on instead of .50 there are more right ones, and many more wrong ones. Beside a fact that the message or one
# of its sentences found it needs BESIDE: on five sets of 2,491 long messages that leaves 30 of 37 right ones and 1 of
# 21 wrong ones, which were about the same thing or person and not what was asked.
JOINED_PAIRS, JOINED, BESIDE = 3, .50, .90
# (judge profile, adapter SHA-256) -> its own JOINED and BESIDE, where they were picked anew with it.
TWO: dict[tuple, tuple[float, float]] = {("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4"): (0.4334, 0.8211),
    ("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4 long"): (0.251, 0.6679)}
MOST = 32  # sentences; the shortest neighbours are joined beyond that
_MARKS = "。！？!?；;.\n"
_COMMA = re.compile(r"，|(?<!\d),|,(?!\d)")  # not the one inside 1,200
_OPEN, _CLOSE = "“「『（(【[《", "”」』）)】]》"  # not ‘ ’: the second is also the English apostrophe
_ABBREVIATION = re.compile(r"(?:\b(?:e\.g|i\.e|etc|vs|mr|mrs|ms|dr|no|st|approx)|\b[A-Za-z]|\d)\.$", re.I)


def split(message: str) -> list[str]:
    """At most MOST sentences of *message*, each at most MAX_QUERY_CHARS long. A mark inside quotes or brackets does
    not cut, nor a full stop with no space after it or after an abbreviation, an initial or a number."""
    limit = judged_recall.MAX_QUERY_CHARS
    text = user_input.ends(message, MOST * limit)
    parts, start, depth, straight = [], 0, 0, False
    for i, ch in enumerate(text):
        after = text[i + 1:i + 2]
        depth += (ch in _OPEN) - (ch in _CLOSE and depth > 0)
        straight ^= ch == '"'
        if (ch not in _MARKS or depth or straight or after in _MARKS + _CLOSE + '"'
                or (ch == "." and (after.strip() or _ABBREVIATION.search(text[max(start, i - 8):i + 1])))):
            continue
        parts.append(text[start:i + 1].strip())
        start = i + 1
    out: list[str] = []
    for part in filter(None, [*parts, text[start:].strip()]):
        if out and min(len(out[-1]), len(part)) < 4:  # a scrap of a sentence goes with its neighbour
            out[-1] += (" " if out[-1][-1].isascii() else "") + part
        else:
            out.append(part)
    if len(out) == 1:
        out = _at_commas(out[0])
    out = [user_input.ends(part, limit) for part in out]
    joined = [len(a) + len(b) for a, b in pairwise(out)]
    while len(out) > MOST:
        at = joined.index(min(joined))
        out[at:at + 2] = [user_input.ends(out[at] + " " + out[at + 1], limit)]
        near = max(at - 1, 0)  # only the lengths beside the join change: a paste has thousands of lines
        joined[near:at + 2] = [len(a) + len(b) for a, b in pairwise(out[near:at + 2])]
    return out


def _at_commas(text: str) -> list[str]:
    """A message typed with no mark but commas, in stretches of about twenty characters (forty of a Latin script). Not
    clause by clause: half a sentence without its condition brings facts that the condition rules out."""
    clauses = _COMMA.sub("\\g<0>\0", text).split("\0")
    if len(clauses) < 3 or len(text) <= 40:
        return [text]
    enough = 20 if re.search("[\u4e00-\u9fff]", text) else 40
    out = [""]
    for clause in clauses:
        if len(out[-1]) >= enough:
            out.append("")
        out[-1] += clause
    if len(out) > 1 and len(out[-1].strip()) < enough / 2:
        out[-2:] = [out[-2] + out[-1]]
    return [part.strip() for part in out]


def _judge(identity: dict) -> tuple:
    return identity.get("judge_profile"), identity.get("judge_adapter_sha256")


def _cut(identity: dict) -> float | None:
    return CUT.get(_judge(identity))


def asked(provider, message: str, identity: dict) -> list[str]:
    """The sentences of *message* worth a lookup of their own, for the judge of *identity*."""
    return lookups(provider, message, identity)[0]


def lookups(provider, message: str, identity: dict) -> tuple[list[str], list[str], list[tuple[str, int, int]]]:
    """(The sentences of *message* worth a lookup of their own, for the judge of *identity*; the others; each two in a
    row, as they stand in the message, that are worth one together: their text, and the places of the two, counted
    through the first list and on through the second.) No two of a message of two: the whole of it is read already."""
    cut = split(message) if _cut(identity) is not None else []
    if len(cut) < 2:
        return [], [], []
    asks = [provider._asks(s) for s in cut]
    order = sorted(range(len(cut)), key=lambda i: not asks[i])  # stable: the two lists, each in the message's order
    place = {i: n for n, i in enumerate(order)}
    both = [(a + (" " if a[-1].isascii() else "") + b, place[i], place[i + 1]) for i, (a, b) in enumerate(pairwise(cut))]
    return ([cut[i] for i in order if asks[i]], [cut[i] for i in order if not asks[i]],
            [two for two in both if len(two[0]) <= judged_recall.MAX_QUERY_CHARS and provider._asks(two[0])]
            if len(cut) > 2 else [])


def added(provider, message: str, shown: list, fact, fits, identity: dict, seconds: float,
          read: tuple | None = None, two: tuple = ((), None), lately: set = frozenset()) -> list[int]:
    """The facts a sentence of *message* brings beside the ones *shown* for the whole, best first. *fact(id)* reads one
    and *fits(sentence, fact, strict)* makes the base's checks. *read*: the sentences asked beside the whole, and the
    judge's rows for them; None in place of the rows, from a sidecar that reads them on their own: it is asked now.
    *two*: the texts of two in a row and the rows for them, read beside the whole or not at all. *lately*: what *fits*
    refuses only because a turn before gave it, filled as it refuses: found, though not given. Any failure adds
    nothing."""
    cut, room = _cut(identity), provider._sem_total_cap - len(shown)
    sentences, rows = read or (asked(provider, message, identity), None)
    if cut is None or room <= 0 or not (sentences or two[1]) or sentences and rows is None and seconds < 0.15:
        return []
    judge = _judge(identity)
    try:
        if sentences and rows is None:
            rows = provider._sidecar("/pieces", {"queries": sentences, "k": PAIRS, "min_trust": provider._sem_min_trust},
                                     seconds)["facts"]
        best: dict[int, float] = {}
        for asked_with, read_rows, alone, beside in ((sentences, rows, cut, cut), (*two, *TWO.get(judge, (JOINED, BESIDE)))):
            needed = beside if shown or best or lately else alone
            for row in read_rows or ():
                sentence, fact_id, strict = asked_with[row["query"]], row["fact_id"], row["strict"]
                f = None if fact_id in shown or not math.isfinite(strict) else fact(fact_id)
                if not f:
                    continue
                words = bool(provider._retriever.relevant(sentence, [f], provider._min_coverage))
                p = judged_recall.probability(strict, words, row["rank"] == 0, judge)
                if p >= needed and p > best.get(fact_id, 0.0) and fits(sentence, f, strict):
                    best[fact_id] = p
        return sorted(best, key=lambda i: (-best[i], i))[:room]
    except Exception as e:  # noqa: BLE001 - the whole message's facts stand
        logger.debug("holographic-semantic: sentences not looked up (%s)", lifecycle.failed(e))
        return []
