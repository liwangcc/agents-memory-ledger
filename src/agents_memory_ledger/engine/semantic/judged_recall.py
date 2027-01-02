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

from collections import Counter
import heapq
import math
import re

_STRICT, _WORDS, _CLOSEST, _BIAS = 0.5502, 0.5578, 2.3547, -2.1772  # round2/model.json
# KEEP was 0.03: a fact sharing one name with a message stayed though the judge found it off it. The word stream
# already counts in the probability (words); on J-dev, KEEP = ADD cut the noise rows from 32 to 11 (docs/SAVING-SCOPE.md)
ADD, KEEP = 0.2, 0.2
# Only the measured profile and adapter pairs override ADD and KEEP.
_INSTINCT_E3 = "db39cba3acb750d7c20de26e97455668d32105022afe242c70142392b902e01e"
_INSTINCT_E2 = "3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2"
_SHOW = {("instinct-2b-int8", _INSTINCT_E2): .10,
         ("instinct-2b-bf16", _INSTINCT_E3): .50,
         ("instinct-2b-int8", _INSTINCT_E3): .55,
    ("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4"): 0.1353,
    ("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4 long"): 0.0815}
# The strict logit from which a fact is given though it lacks a name the message has (retrieval.names_fit). That check
# is for a fact offered on its cosine: Peter's birthday is as close as Lena's. This judge reads both names itself. Three
# writers' questions, read as recorded: 86 more right facts and 7 more wrong ones (training/runs/push-rule-20261223).
# Any other judge: not measured, the names decide.
OVER_NAMES = {("instinct-2b-int8", _INSTINCT_E2): 3.0,
    ("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4"): 2.25,
    ("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4 long"): -0.25,
    ("instinct-4b-int4", "e52497cb8986e54be885cf4b355c2ca9c535a8349f8c9f7246495430d95b91eb"): -math.inf}  # its bars are for what it reads, whatever the names
# A fact whose own reading is below 0 is given for being the closest, or for a word it shares with the message. That
# speaks for it while nothing reads better: with another fact more than this far above it, it is left out, also when
# that one is not given because a turn before gave it. (The distance for the closest fact, the one for any other, and what
# a reading has to be below for it, where that is not 0.)
# Three writers' messages, read as recorded: 69 of 932 wrong facts fewer, 2 of 2,354 right ones
# (training/runs/push-far-behind-20261224). Any other judge: not measured, nothing is left out.
FAR_BEHIND: dict[tuple, tuple] = {("instinct-2b-int8", _INSTINCT_E2): (8.0, 5.0),
    ("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4"): (8.0, 5.0, 0.25),
    ("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4 long"): (8.0, 5.0, -1.25)}
# Until 2026-12-12 the two closest by cosine were listed whatever the judge found, after a second (generic) reading.
# On J-dev (recall-lora's archived scores; not yet judged on J-H) the four closest by cosine put pointers on 98 of
# the 123 messages that need no fact and listed 21 of the 22 targets not shown. A floor of -3.5: 10 of 123, 11 of
# 22, in 84 lines; -1.0: 1 of 123, 7 of 22, in 22 lines.
POINTERS, POINTER_STRICT, POINTER_COS = 2, -1.0, 0.40  # how many; the floors of the strict logit and of cosine
TOP_K = 10  # how many of the closest facts /judge returns beside the base's block; its judge reads the first few
MAX_QUERY_CHARS = 500  # a longer message is not judged: the pair would be read by its first lines

# Bounded query-time 2-hop expansion (CUDA judge only): rare lexical clues from the top Hop-1 shown facts pull
# unvisited linked facts, which the same local judge verifies against (query + Hop-1 facts). Measured on
# synthetic-semantic (100q) and recall-race J-dev (258q, 199-fact stores): TWO_HOP_STRICT=3.0 adds 0 extra noise
# on both overall suites while raising 2-hop bridge->leaf recall from 44.4% to 88.9% with 0 same-entity distractors.
TWO_HOP_STRICT = 3.0
TWO_HOP_SOURCES = 2
TWO_HOP_CANDIDATES = 6
TWO_HOP_MAX_ADDED = 2
TWO_HOP_MAX_DF_RATIO = 0.15
TWO_HOP_MAX_DF_FLOOR = 5
TWO_HOP_MAX_CONTEXT_CHARS = 900

_TWO_HOP_TOKEN = re.compile(r"[#A-Za-z0-9][A-Za-z0-9_.\-]{2,}|[\u0400-\u04ff]{3,}|[\u4e00-\u9fff]{2,4}")
_TWO_HOP_STOP = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were", "have", "has",
    "not", "all", "can", "use", "uses", "using", "only", "must", "never", "every", "after",
    "before", "into", "over", "under", "than", "when", "where", "what", "which", "who", "how",
    "always", "instead", "without", "within", "default", "local", "time", "days", "day",
    "必须", "需要", "固定", "统一", "默认", "自动", "所有", "进行", "执行", "使用", "要求",
    "禁止", "不能", "超过", "小时", "分钟", "每周", "每天", "每月", "没有", "不要", "可以",
    "для", "или", "что", "как", "при", "без", "под", "над", "это", "все", "его", "она", "они",
})


# (judge profile, adapter SHA-256) -> what a word in common and being the closest add for it, where they were picked anew.
BONUS: dict[tuple, tuple[float, float]] = {("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4 long"): (0.0, 1.3)}


def probability(strict: float, words: bool, closest: bool, judge: tuple | None = None) -> float:
    shared, nearest = BONUS.get(judge, (_WORDS, _CLOSEST))
    return 1.0 / (1.0 + math.exp(-(_STRICT * strict + shared * words + nearest * closest + _BIAS)))


# A judge may have limits of its own for longer messages: rows for (judge profile, adapter SHA-256 + LONGER) in every
# table of limits. A short question (a nickname, a typing error, all capitals) is read low whatever it asks, and being the
# closest is what brings its fact; a long message has a closest fact too, and mostly it is beside the point.
LONGER, LONG = " long", 60  # LONG: how much a message says at the most to be a short one (says)


def says(message: str) -> int:
    """How much a message says: a Chinese character counts two, any other one."""
    return len(message) + sum("\u3400" <= c <= "\u9fff" for c in message)


def by_length(identity: dict, message: str) -> dict:
    """The judge of *identity* as the tables of limits know it for *message*: itself, or its rows for longer ones."""
    own = f"{identity.get('judge_adapter_sha256')}{LONGER}"
    if (identity.get("judge_profile"), own) not in _SHOW or says(message) <= LONG:
        return identity
    return {**identity, "judge_adapter_sha256": own}


def far_behind(judge, strict: float, best: float, closest: bool) -> bool:
    """Whether a fact reads too far under the best one read with it (FAR_BEHIND, by the judge's profile and adapter)."""
    nearest, others, under = (*FAR_BEHIND.get(judge, (math.inf, math.inf)), 0.0)[:3]
    return strict < min(under, best - (nearest if closest else others))


# (judge profile, adapter SHA-256) -> the logit from which the one fact that reads best, of all that was read for a message, is
# given though it passes no limit: a sentence's limit is for five pairs, and the best of them is right more often than any
# other. Given for being the best, not to have something to give: of the messages that get nothing, seven in ten need
# nothing. The user's idea; counted in training/runs/mlp-20261228. Any other judge: not measured, nothing is added.
BEST = {("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4"): -1.0,
    ("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4 long"): -1.0}


def best(identity: dict, *read) -> int | None:
    """The fact that reads best among the rows *read* for a message (each a list of them, or None), where that is enough
    to be given for (BEST). Rows that are none bring nothing."""
    bar = BEST.get((identity.get("judge_profile"), identity.get("judge_adapter_sha256")))
    if bar is None:
        return None
    try:
        rows = [(row["strict"], row["fact_id"]) for some in read for row in some or () if row.get("strict", -math.inf) >= bar]
        return max(rows, key=lambda row: row[0])[1] if rows else None
    except (AttributeError, KeyError, TypeError):  # oddly answered: what passed its limits stands
        return None


def decide(facts: list, base: list, words: set, ask: bool, tau: float, cap: int, addable,
           judge_profile: str | None = None, *, judge_adapter_sha256: str | None = None) -> tuple[list, list]:
    """(fact ids shown in full, best first; fact ids listed as pointers).

    *facts*: /judge rows (fact_id, cos, rank; strict where the judge read the fact)
    of the base's block and the closest facts, in that order; *base*: the block's ids; *words*: the ids the word stream admitted; *ask*: the
    message is worth a semantic look; *addable(fact_id)*: the base's checks for a fact it did not show (asked only
    when needed)."""
    judge = (judge_profile, judge_adapter_sha256) if (
        isinstance(judge_profile, str) and isinstance(judge_adapter_sha256, str)) else None
    cut = _SHOW.get(judge)
    add_cut, keep_cut = (ADD, KEEP) if cut is None else (cut, cut)
    block, room = set(base), len(base) < cap
    shown = []
    for f in facts:
        # The sidecar's judge reads the block and the closest few (managed_server.JUDGE_NEAREST): the other close
        # facts are neither shown nor listed.
        if "strict" not in f and f["fact_id"] not in block:
            continue
        p = probability(f["strict"], f["fact_id"] in words, f.get("rank") == 0, judge)
        if f["fact_id"] in block:
            keep = p >= keep_cut
        else:
            today = room and f.get("rank") == 0 and (f.get("cos") or 0.0) >= tau  # what recall appends unjudged
            keep = ask and (p >= add_cut or (today and p >= keep_cut)) and addable(f["fact_id"])
        if keep:
            shown.append((p, f))
    best = max((f["strict"] for f in facts if math.isfinite(f.get("strict", math.nan))), default=0.0)
    shown = [(p, f["fact_id"]) for p, f in shown if not far_behind(judge, f["strict"], best, f.get("rank") == 0)]
    shown.sort(key=lambda item: -item[0])
    del shown[cap:]
    ids = [fact_id for _, fact_id in shown]
    if not ask:
        return ids, []
    near = [f for f in facts if f["fact_id"] not in ids and f.get("strict", -math.inf) >= POINTER_STRICT
            and (f.get("cos") or -1.0) >= POINTER_COS]
    return ids, [f["fact_id"] for f in sorted(near, key=lambda f: -f["strict"])[:POINTERS]]


def two_hop_tokens(content: str, keywords) -> frozenset[str]:
    """Lexical clue tokens extracted from a fact's keywords and content for rare-term 2-hop bridging."""
    tokens: set[str] = set()
    for raw in keywords or ():
        kw = str(raw).strip().lower()
        if len(kw) >= 2 and kw not in _TWO_HOP_STOP and not (kw.isdigit() and len(kw) < 4):
            tokens.add(kw)
            for sub in _TWO_HOP_TOKEN.findall(kw):
                if sub not in _TWO_HOP_STOP and not (sub.isdigit() and len(sub) < 4):
                    tokens.add(sub)
    for tok in _TWO_HOP_TOKEN.findall((content or "").lower()):
        if tok not in _TWO_HOP_STOP and not (tok.isdigit() and len(tok) < 4):
            tokens.add(tok)
    return frozenset(tokens)


def build_two_hop_index(rows: list[dict], split_tags) -> tuple[dict[str, set[int]], dict[int, frozenset[str]], dict[str, int], int]:
    """In-memory inverted index over recallable store rows, cached per store facts_version()."""
    inverted: dict[str, set[int]] = {}
    fact_tokens: dict[int, frozenset[str]] = {}
    for row in rows:
        fid = int(row["fact_id"])
        _, keywords = split_tags(row.get("tags") or "")
        toks = two_hop_tokens(row.get("content") or "", keywords)
        fact_tokens[fid] = toks
        for tok in toks:
            inverted.setdefault(tok, set()).add(fid)
    doc_freq = {tok: len(postings) for tok, postings in inverted.items()}
    return inverted, fact_tokens, doc_freq, len(fact_tokens)


def two_hop_candidates(shown_ids: list[int], index: tuple, *, max_cands: int = TWO_HOP_CANDIDATES) -> list[int]:
    """Unvisited fact ids linked via rare (non-hub) lexical tokens shared with the top Hop-1 shown facts."""
    if not shown_ids:
        return []
    inverted, fact_tokens, doc_freq, total = index
    if total < 2:
        return []
    visited = set(shown_ids)
    max_df = max(TWO_HOP_MAX_DF_FLOOR, int(total * TWO_HOP_MAX_DF_RATIO))
    scores: Counter[int] = Counter()
    for src in shown_ids[:TWO_HOP_SOURCES]:
        # Sum in a fixed order across hash seeds, then break ties at the shortlist boundary by fact id.
        for tok in sorted(fact_tokens.get(src, ())):
            freq = doc_freq.get(tok, 0)
            if freq < 2 or freq > max_df:
                continue
            idf = math.log((total + 1) / (freq + 1)) + 1.0
            for dst in inverted[tok]:
                if dst not in visited:
                    scores[dst] += idf
    return heapq.nsmallest(max_cands, scores, key=lambda fid: (-scores[fid], fid))


def two_hop_query(query: str, bridge_facts: list[dict]) -> str:
    """Contextual query pairing the user's message with the top Hop-1 recalled facts for 2-hop judging."""
    lines = [" ".join((f.get("content") or "").split()) for f in bridge_facts[:TWO_HOP_SOURCES]]
    lines = [f"- {line}" for line in lines if line]
    if not lines:
        return query
    text = f"{query}\n[Already recalled]\n" + "\n".join(lines)
    return text[:TWO_HOP_MAX_CONTEXT_CHARS]


def two_hop_pick(rows: list[dict], *, limit: int, addable) -> list[int]:
    """Admit 2-hop candidates whose contextual strict logit reaches TWO_HOP_STRICT, best first."""
    if limit <= 0 or not rows:
        return []
    cap = min(limit, TWO_HOP_MAX_ADDED)
    seen, picked = set(), []
    for row in rows:
        if not isinstance(row, dict):
            return []
        fid, score = row.get("fact_id"), row.get("strict")
        if (type(fid) is not int or fid in seen or type(score) not in (float, int) or not math.isfinite(score)):
            return []
        seen.add(fid)
        if score >= TWO_HOP_STRICT and addable(fid):
            picked.append((score, fid))
    picked.sort(key=lambda item: (-item[0], item[1]))
    return [fid for _, fid in picked[:cap]]
