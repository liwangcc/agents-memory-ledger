"""The second round of a wide recall (wide_recall.py): the service widens the search itself, no model rewrites it.

  keys   the rarest words that the best SEEDS facts share with other facts of the store, searched for by word
  table  the question's words with the store's words that mean nearly the same, searched for by word

Each adds at most TAKE facts to the pool. The judge reads every one of them against the question as it was asked, and
wide_recall's rule still decides what is shown: a second round costs reading, not lines. The settings and their
numbers are in training/runs/expand-20261223.

What means nearly the same is told by the words' own BGE-M3 vectors. They are kept in memory only, so a fact that is
deleted leaves none of its words on disk; the words of a store are learned in the background, and until then the
table holds the words learned so far.
"""
from __future__ import annotations

import logging
import math
import re
import threading
from collections import Counter, defaultdict

from agents_memory_ledger import lifecycle

from . import _orig_text as _text

logger = logging.getLogger(__name__)

SEEDS, KEYS, TAKE = 5, 3, 4  # 4: ten found one question more of 1,527, for 12 more facts read each time
# The smallest store it was measured to do no harm in. In one of about thirty facts the first round has read most of
# them, and the second brought in the unrelated rest: 5% more facts shown, and no question answered better.
LEAST = 300
SHARED = 30  # a word that more facts than this hold tells none of them apart
ALIKE, NEAR = 0.70, 5  # the cosine two words need, and how many words stand beside one of the question's
CHUNK = 128  # words a request: another session's turn gets in between
MOST = 20_000  # shortcut: words beyond this (80 MB of vectors) are not learned; keep the vectors on disk by then
_HAN = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_RUN = re.compile(rf"([{_HAN}]+)|[^\W_{_HAN}]+")


def tokens(text: str) -> list[str]:
    """The words of a text, folded; Chinese split with the engine's dictionary."""
    out = []
    for run in _RUN.finditer(_text._fold_text(text.lower())):
        out += _text.zh_words(run.group()) if run.group(1) else [run.group()]
    return out


def telling(word: str) -> bool:
    """A word that can say what a fact is about: no number, and not one or two letters or a single character."""
    return not word.isdigit() and len(word) > (1 if _RUN.fullmatch(word).group(1) else 2)


def _search(words, bags, holds, read) -> list[int]:
    """BM25: the TAKE best facts for *words* that are not among those *read*."""
    size = {i: sum(bag.values()) for i, (_, bag) in bags.items()}
    mean, scores = sum(size.values()) / len(size), Counter()
    for word in sorted(words):
        held = holds.get(word, ())
        idf = math.log1p((len(size) - len(held) + .5) / (len(held) + .5))
        for i in held:
            n = bags[i][1][word]
            scores[i] += idf * n * 2.2 / (n + 1.2 * (.25 + .75 * size[i] / mean))
    return [i for i in sorted(scores, key=lambda i: (-scores[i], i)) if i not in read][:TAKE]


class Widener:
    """*embed(words)* gives the vectors of the store's words, off the caller's thread."""

    def __init__(self, embed):
        self._embed = embed
        self._bags: dict = {}  # fact id -> (its text, its words counted)
        self._vectors: dict = {}
        self._learning = threading.Lock()

    def more(self, question: str, texts: dict, scores: dict, embed) -> list[int]:
        """The facts of *texts* {fact id: text} a second round adds to those the judge has read, *scores* {fact id:
        reading}: at most 2 * TAKE. *embed*: the vectors of the question's words, in the time the caller has left."""
        if len(texts) <= len(scores):
            return []
        old = self._bags  # another session may search while this one waits for vectors: each works on its own bags
        self._bags = bags = {i: old[i] if i in old and old[i][0] == t else (t, Counter(tokens(t)))
                             for i, t in texts.items()}
        holds = defaultdict(list)
        for i, (_, bag) in bags.items():
            for word in bag:
                holds[word].append(i)
        asked = set(tokens(question))
        best = [i for i in sorted(scores, key=lambda i: (-scores[i], i)) if i in bags][:SEEDS]
        keys = {word for i in best for word in sorted(
            (w for w in bags[i][1] if w not in asked and 2 <= len(holds[w]) <= SHARED and telling(w)),
            key=lambda w: (len(holds[w]), w))[:KEYS]}
        found = _search(keys, bags, holds, scores)
        try:
            alike = self._alike([w for w in sorted(asked) if telling(w)], sorted(filter(telling, holds)), embed) - asked
        except Exception as e:  # noqa: BLE001 - the words found so far are still a second round
            logger.debug("holographic-semantic: no word table (%s)", lifecycle.failed(e))
            alike = set()
        return list(dict.fromkeys(found + (_search(asked | alike, bags, holds, scores) if alike else [])))

    def _alike(self, asked: list[str], stored: list[str], embed) -> set[str]:
        """The words of the store that stand beside one of *asked*."""
        import numpy as np
        have = self._vectors
        known = [w for w in stored if w in have]
        lacking = [w for w in stored if w not in have][:max(0, MOST - len(known))]
        if lacking or len(have) > len(known):
            self._learn(set(stored), lacking)
        if not known or not asked:
            return set()
        new = [w for w in asked if w not in have]
        mine = {**have, **(embed(new) if new else {})}
        cosine = np.stack([mine[w] for w in asked]) @ np.stack([have[w] for w in known]).T
        return {known[j] for word, row in zip(asked, cosine)
                for j in [j for j in np.argsort(-row, kind="stable")[:NEAR + 1] if known[j] != word][:NEAR]
                if row[j] >= ALIKE}

    def _learn(self, stored: set[str], lacking: list[str]) -> None:
        """Forget the words the store no longer holds and learn the *lacking* ones, off the caller's thread."""
        if not self._learning.acquire(blocking=False):
            return

        def run():
            try:
                self._vectors = {w: v for w, v in self._vectors.items() if w in stored}
                for at in range(0, len(lacking), CHUNK):
                    self._vectors = {**self._vectors, **self._embed(lacking[at:at + CHUNK])}
            except Exception as e:  # noqa: BLE001 - the next search goes on from here
                logger.debug("holographic-semantic: the word table stopped (%s)", lifecycle.failed(e))
            finally:
                self._learning.release()

        threading.Thread(target=run, daemon=True, name="ledger-words").start()
