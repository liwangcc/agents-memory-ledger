"""Wide recall: the layout of a recall the model asked for itself (source "explicit"), with a measured judge.

Recall before a turn pushes facts nobody asked for, so judged_recall shows one only when the judge is nearly sure
and the fact is the closest of the store or shares the message's words. A recall the model asked for is a search:
missing the fact costs more than a line too many. Here the judge reads a deeper pool, its reading alone orders the
facts, and the ones close to the best are shown.

  pool   the base's block, the first LEXICAL of the base's word candidates (whatever the coverage gate said of
         them) and the dense_budget(store size) closest facts by cosine
  order  the judge's strict logit, best first
  shown  at most TOP facts whose logit is within the judge's gap of the best one's (RULES; a narrower one for the
         last place, and for a search of a few words: WORDS) and reaches its floor;
         the base's safety and repeat checks still apply, its name check does not (the judge read both texts)

Provider is the engine's provider with this layout added: it behaves as its parent unless the engine was given
semantic_wide, the host says the recall is one the model asked for, and the sidecar's judge is one RULES knows.
With semantic_expand a second round reads the facts widen.py adds to the pool (2B alone, not behind or instead of hs).
With explicit_names, a number of tokens, the store's other facts follow by name (name_list.py), whatever judge there is.
The /wide route reads the complete pool under one lock. Older sidecars and standard judges use /judge. Whatever fails here leaves the parent's layout to decide.

Every constant was measured on 2026-12-19 with BGE-M3 on the public LoCoMo and LongMemEval libraries
(results/pipeline-20261219): diagnostic sets, not a blind test.
"""
from __future__ import annotations

import logging
import math
import re
import time

from agents_memory_ledger import lifecycle

from . import SemanticHolographicProvider, judged_recall, name_list, secret_in, widen
from . import _orig  # the base engine: its truthiness of a setting

logger = logging.getLogger(__name__)

# How many of the closest facts the judge reads. In a store about one subject the rank of the wanted fact grows
# with the store (thinning a 600-fact library: evidence for 90% of the questions sits in the closest 6 of 75
# facts, 11 of 150, 21 of 300, 43 of 600), so the depth is a share of the store between two bounds. Facts about
# other subjects cost no depth (ten libraries merged into one of 5,900 facts: 1,294 -> 1,284 questions reached at
# 20). On LoCoMo, 7% against 3.5% of the store found 31 more of 1,527 questions for 16 more pairs a question.
DENSE_SHARE, DENSE_MIN, DENSE_MAX = 0.07, 10, 40
LEXICAL = 10  # word candidates beyond the tenth added 5 hits of 1,527 for 9 more pairs a question
TOP = 5
# (reranker profile, adapter SHA-256; None is the bare base) -> (gap, floor, last). gap: how many logits under the best
# fact a fact may read and still be shown; floor: a fact reading under it is not shown, the best one included (None:
# no floor); last: (a, b), the last place asks for a reading within a + b * the best one's, never more than gap (None:
# the same as the others). Logits of different models and adapters are on different scales, so both belong to the judge, like
# judged_recall's display thresholds. Each gap is the smallest that kept 99% of the hits of showing five on LoCoMo
# conversations 0-4 (table calibrate; on 5-9 it kept 98.4% of them with 57% of the other bodies). A judge without a
# row keeps the usual layout: measure it first (results/pipeline-20261219/README.md says how).
RULES = {
    # Instinct 2B without an adapter. The floor is the highest of three tried that took no hit on either set, read
    # on the product's own pools: -1.5 took one of 72 on LongMemEval (its two facts read -1.75 and -1.81). At -2.5
    # the 30 LongMemEval questions without an answer in the store get 78 facts instead of 133.
    # The fifth fact shown is the one that is least often evidence: held closer, 1 of 2,377 hits is lost for 4% to 8%
    # fewer other bodies (training/runs/wide-gap-tighten-20261224). Measured with INT8 reading the whole pool only.
    ("instinct-2b-bf16", None): (3.0, -2.5, None),
    ("instinct-2b-int8", None): (3.0, -2.5, (2.0, .1)),  # results/sidecar-20261220/calibrate.json
    ("hs-rerank-1", None): (6.0, None, None),
}
# A few words instead of a sentence ask nothing that a fact could answer or leave open: the judge's readings of them lie
# closer together, so the gap is narrower. One word alone also ranks the facts poorly by its vector, and its readings
# lie around zero: more of the closest are read, and what follows the best has a floor of its own. (The gap, how many
# are read for one word, that floor; training/runs/search-by-keywords-20261224.) A judge without a row, and one that
# reads only what another picked, treats words as a sentence: not measured.
WORDS = {("instinct-2b-int8", None): (2.0, 20, -1.5)}
_HAN = re.compile("[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_SENTENCE = re.compile(  # its marks, the words a question asks with, a verb's helpers; a noun with one of them is a
    # sentence too, which only keeps the wider gap
    r"[?？!！。；;，,：:]|\.(?:\s|$)|\b(?:(?:who|what|which|when|where|why|how)s?|whose|is|are|was|were|do|does|did|has|have"
    r"|had|can|could|will|would|should|must|i|me|we|you|my|our)\b|n['’]t\b"
    r"|[吗呢吧谁哪几啥咋怎么何]|多[少久大长远高重快宽厚深贵]|[能可是]否|(.)不\1|有没有|有无|还是|了没", re.I)
TIMEOUT = 5.0  # seconds for all its requests: 2B reads about 35 pairs a second on a laptop GPU, up to 57 pairs here
CHUNK = 16  # facts a scores_only request: the sidecar reads under one lock, another session's turn gets in between


def dense_budget(facts: int, maximum: int = DENSE_MAX) -> int:
    """How many of the closest facts the judge reads in a store of *facts* facts."""
    return max(0, min(facts, max(DENSE_MIN, min(maximum, round(DENSE_SHARE * facts)))))


def keywords(query: str) -> str:
    """What a *query* that is no sentence is: "word" (one, or up to four Chinese characters) or "words"; "" for one."""
    words = query.split()
    if not 0 < len(words) <= 6 or _SENTENCE.search(query) or any(len(w) > 8 for w in words if _HAN.search(w)):
        return ""
    return "word" if len(words) == 1 and len(_HAN.findall(query)) <= 4 else "words"


def rule_of(said: dict) -> tuple | None:
    """The rule of the judge a sidecar's /health or /judge answer names; None when it names no adapter
    (a sidecar from before it reported one, whose scale cannot be told) or one that was not measured."""
    if "judge_adapter_sha256" not in said:
        return None
    return RULES.get((said.get("judge_profile"), said["judge_adapter_sha256"]))


def decide(rows: list, addable, gap: float, floor: float | None = None, last: tuple | None = None,
           cap: int = TOP, rest: float | None = None) -> tuple[list, list]:
    """(fact ids shown in full, best first; fact ids listed as pointers) from rows of {fact_id, strict}.

    *addable(fact_id)*: the base's safety and repeat checks. A fact that fails them is passed over and the next
    one takes its place; the gap is measured from the best fact that is shown. *rest*: a floor for those that follow
    it. The pointers are the next best readings down to judged_recall's floor: the judge read every one of them, so
    cosine sets no floor here."""
    read = sorted((f for f in rows if type(f.get("strict")) in (int, float) and math.isfinite(f["strict"])),
                  key=lambda f: (-f["strict"], f["fact_id"]))
    shown, best = [], None
    for f in read:
        under_floor = floor is not None and f["strict"] < floor or shown and rest is not None and f["strict"] < rest
        room = min(gap, last[0] + last[1] * best) if last and shown and len(shown) == cap - 1 else gap
        if len(shown) >= cap or under_floor or (best is not None and f["strict"] < best - room):
            break
        if addable(f["fact_id"]):
            best = f["strict"] if best is None else best
            shown.append(f["fact_id"])
    near = [f["fact_id"] for f in read if f["fact_id"] not in shown and f["strict"] >= judged_recall.POINTER_STRICT]
    return shown, near[:judged_recall.POINTERS]


class Provider(SemanticHolographicProvider):
    def __init__(self, config=None):
        super().__init__(config=config)
        self._wide = _orig.is_truthy_value((config or {}).get("semantic_wide", False))
        self._wide_hs = _orig.is_truthy_value((config or {}).get("semantic_wide_hs", False))
        self._names = int((config or {}).get("explicit_names", 0))
        self._name_lines: dict = {}  # name_list's: fact id -> its text, its tags and the line made of them
        self._widener = None
        if _orig.is_truthy_value((config or {}).get("semantic_expand", False)):  # no recall watches what it learns
            self._widener = widen.Widener(lambda words: self._word_vectors(words, self.transport or self._request))

    @property
    def judge_on(self):
        return self._judge or (self._wide_hs and getattr(self._turn, "wide", False))

    def prefetch(self, query: str, *, session_id: str = "", lexical_only: bool = False, wide: bool = False,
                 message: str = "", before: str = "", seen=()) -> str:
        self._turn.wide = wide and self._wide
        names = name_list.Search(lexical_only or bool(secret_in(query))) if wide and self._names and query else None
        self._turn.names = names
        try:
            block = super().prefetch(query, session_id=session_id, lexical_only=lexical_only,
                                     message="" if wide else message, before="" if wide else before, seen=seen)
            return name_list.behind(self, query, block, names, self._names) if names else block
        finally:
            self._turn.wide, self._turn.names = False, None

    # What a search leaves for the list of names behind it: the facts that share its words, whether the sidecar failed,
    # and where there is no judge the order of the whole store, in the one request that asks for the closest fact.
    def _off_layout(self, query, meaning, key, turn, candidates=None):
        out, names = super()._off_layout(query, meaning, key, turn, candidates), getattr(self._turn, "names", None)
        if names:
            names.words = [f["fact_id"] for f in candidates or ()]
            if (getattr(self._turn, "state", None) or {}).get("failed"):
                names.near = []
        return out

    def _sidecar_candidates(self, query: str) -> list:
        names = getattr(self._turn, "names", None)
        if not names:
            return super()._sidecar_candidates(query)
        return name_list.nearest(self, query, names, self._sidecar, self._sem_timeout)

    def _judged(self, query: str, key: str, turn: int, candidates: list, out: tuple, state: dict) -> tuple:
        """Near misses are listed as pointers for a search alone, and not where it lists the store by name. Under a
        message they were never shown to help (the user's decision, 2027-01-01). Taken out here, the deeper look does not
        count them as seen either."""
        result = super()._judged(query, key, turn, candidates, out, state)
        if getattr(self._turn, "message", "") or getattr(self._turn, "names", None):
            state["pointers"] = []
        return result

    def _judge_block(self, query: str, key: str, turn: int, candidates: list, out: tuple, state: dict) -> tuple:
        # a search needs one word that carries meaning, not a turn's two: the model sends "FK28 口径", not a sentence
        if getattr(self._turn, "wide", False) and _orig.embeddings.worth_asking(query, before_turn=False):
            try:
                health = self._judge_status()
                profile = health.get("wide_profile")
                if health.get("ok") and self._available(health, profile):
                    if not self._worth(query, out[0]):
                        self.observer.judging()
                    return self._wide_block(query, key, turn, candidates, out, state, health)
            except Exception as e:  # noqa: BLE001 - never pause the ordinary judge for an optional search
                logger.debug("holographic-semantic: using ordinary layout (%s)", lifecycle.failed(e))
        if not self._judge:
            return out
        return super()._judge_block(query, key, turn, candidates, out, state)

    def _available(self, health, profile):
        if profile == "hs-rerank-1":
            return self._wide_hs and not self._judge and health.get("device") in ("cpu", "cuda")
        if not (self._judge and health.get("judge") and health.get("device") == "cuda"):
            return False
        if profile:
            return (profile == health.get("judge_profile") and (profile, None) in RULES
                    and health.get("wide_adapter_sha256", "") is None
                    and health.get("wide_prefilter") == ("hs-rerank-1" if self._wide_hs else None))
        return not self._wide_hs and rule_of(health) is not None

    def _wide_scores(self, query, ids, depth, health, timeout=TIMEOUT):
        answer = self._sidecar("/wide", {"query": query, "ids": list(dict.fromkeys(ids)), "k": depth,
                                         "min_trust": self._sem_min_trust}, timeout)
        if (answer.get("judge_profile") != health["wide_profile"] or answer.get("judge_adapter_sha256", "") is not None
                or answer.get("wide_prefilter") != health.get("wide_prefilter")):
            self._judge_health_until = 0.0
            raise ValueError("wide judge changed")
        rows, count = answer["facts"], answer["pool"]
        if (type(count) is not int or not len(set(ids)) <= count <= len(set(ids)) + depth
                or len(rows) != (min(count, 20) if health.get("wide_prefilter") else count)
                or any(type(f["fact_id"]) is not int or type(f["strict"]) not in (int, float)
                       or not math.isfinite(f["strict"]) for f in rows)
                or len({f["fact_id"] for f in rows}) != len(rows)
                or (not health.get("wide_prefilter") and not set(ids) <= {f["fact_id"] for f in rows})):
            raise ValueError("incomplete wide readings")
        return rows

    @staticmethod
    def _word_vectors(words, send, timeout=TIMEOUT):
        import numpy as np
        vectors = send("/embed", {"texts": words}, timeout)["vectors"]
        return {w: np.asarray(v, dtype=np.float32) for w, v in zip(words, vectors, strict=True)}

    def _second_round(self, query, rows, health, deadline):
        """The readings of the facts widen adds; none when it fails or the time is up: the first round stands."""
        try:
            stored = self._store.read("SELECT fact_id, content, tags FROM facts WHERE trust_score >= ?",
                                      (self._sem_min_trust,))
            texts = {f["fact_id"]: " ".join([f["content"], *_orig._split_tags(f["tags"])[1]]) for f in stored}
            more = self._widener.more(
                query, texts, {f["fact_id"]: f["strict"] for f in rows},
                lambda words: self._word_vectors(words, self._sidecar, deadline - time.monotonic()))
            left = deadline - time.monotonic()
            return self._wide_scores(query, more, 0, health, left) if more and left > 0.2 else []
        except Exception as e:  # noqa: BLE001
            logger.debug("holographic-semantic: no second round (%s)", lifecycle.failed(e))
            return []

    def _legacy(self, query, base, words, depth, rule):
        deadline = time.monotonic() + max(self._sem_timeout, TIMEOUT)
        answer = self._sidecar("/judge", {"query": query, "ids": list(dict.fromkeys(base + words)), "k": depth,
                                          "min_trust": self._sem_min_trust}, deadline - time.monotonic())
        if rule_of(answer) != rule:
            self._judge_health_until = 0.0  # the last probe predates a restart with another judge
            raise ValueError("the sidecar changed its judge since it was last probed")
        rows = answer.get("facts")
        if not isinstance(rows, list) or not all(isinstance(f, dict) and type(f.get("fact_id")) is int for f in rows) \
                or not set(base) <= {f["fact_id"] for f in rows}:
            raise ValueError("the sidecar's /judge answer does not cover the block")
        unread = [f["fact_id"] for f in rows if "strict" not in f]  # the closest facts beyond the judge's usual few
        rows = [f for f in rows if "strict" in f]
        try:
            for at in range(0, len(unread), CHUNK):
                asked = unread[at:at + CHUNK]
                left = deadline - time.monotonic()
                if left < 0.2:
                    break
                more = self._sidecar("/judge", {"query": query, "ids": asked, "k": 0, "scores_only": True,
                                                "min_trust": self._sem_min_trust}, left).get("facts")
                if not isinstance(more, list) or not all(isinstance(f, dict) and f.get("fact_id") in asked for f in more):
                    break
                rows += more
        except Exception as e:  # noqa: BLE001 - what the judge has read so far is laid out
            logger.debug("holographic-semantic: wide recall read fewer facts (%s)", lifecycle.failed(e))
        return rows

    def _wide_block(self, query, key, turn, candidates, out, state, health):
        facts, by_meaning = out
        base = [f["fact_id"] for f in facts]
        cascade = health.get("wide_prefilter") == "hs-rerank-1"
        if cascade:
            # The ordinary word pool stops at 15. Ask the same retriever for 20 for this search alone.
            candidates = self._retriever.search(query, min_trust=self._min_trust, limit=20)
        words = [f["fact_id"] for f in candidates[:20 if cascade else LEXICAL]]
        count = self._store.count_facts()
        depth = dense_budget(count, 60 if cascade else DENSE_MAX)
        judge = ((health["wide_profile"], None) if health.get("wide_profile")
                 else (health.get("judge_profile"), health.get("judge_adapter_sha256")))
        few = None if cascade else WORDS.get(judge)
        asked = keywords(query) if few else ""
        if asked == "word":
            depth = max(depth, min(count, few[1]))
        if health.get("wide_profile"):
            rule, deadline = RULES[health["wide_profile"], None], time.monotonic() + TIMEOUT
            rows = self._wide_scores(query, base + words, depth, health)
            if (self._widener and count >= widen.LEAST and not cascade
                    and health["wide_profile"] != "hs-rerank-1"):  # measured with 2B alone
                rows += self._second_round(query, rows, health, deadline)
        else:
            rule = rule_of(health)
            rows = self._legacy(query, base, words, depth, rule)
        known = {f["fact_id"]: f for f in [*candidates, *facts]}

        def fact(fact_id: int):  # a fact neither the block nor the word candidates hold, read once
            if fact_id not in known:
                got = self._store.read("SELECT fact_id, content, tags, trust_score FROM facts "
                                       "WHERE fact_id = ? AND trust_score >= ?", (fact_id, self._sem_min_trust))
                known[fact_id] = dict(got[0]) if got else None
            return known[fact_id]

        def addable(fact_id: int) -> bool:
            f = fact(fact_id)
            return bool(f and self._not_recent(key, f, turn) and self._recallable(f))

        gap, floor, last = (*rule, None)[:3]  # a script's rule may be the pair it was before 2026-12-24
        shown, listed = decide(rows, addable, min(gap, few[0]) if asked else gap, floor, None if cascade else last,
                               rest=few[2] if asked == "word" else None)
        state["pointers"] = [f for f in map(fact, listed) if f and addable(f["fact_id"])]
        state["judged"] = True
        self._sem_warned = False
        return [fact(i) for i in shown], set(by_meaning) | (set(shown) - set(base) - set(words))
