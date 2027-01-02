"""A fact whose name a message says, read with the part of the message that says it.

In a long message (pasted steps, a log, another agent's answer) a machine or a tool is named once. The judge reads the
fact about it with the whole message, or with the two ends of it, and finds it off the subject; the five sentences it
reads by themselves are picked by cosine, and the one that says the name is not among them. So the names it says are
looked up in the titles and keywords of the facts, and in the pass that reads the message (a second one costs more than
the pairs in it) the judge reads up to MOST of those, each with the sentence that says the name and what follows it, up
to CHARS characters. That adds facts; it takes none away and changes no other reading but by rounding.

What is a name. a6000, 3080, codex, a machine's or a tool's own name counts, unless more than NAME_DF facts carry it:
the two who speak in a chat stand in half of its facts, and point to none. A word that anybody uses (应该, 需要, 按照,
should) does not count by itself. The judge's own vocabulary tells them apart: an ordinary word is one piece of it, a
name is several (应该 1, 折页 2, a6000 5). No list of words is kept but the few characters that only join others. A name
found in one fact is one in every fact. A whole keyword of more than one word counts too, up to PHRASE_DF facts.

managed_server.py imports this file by its bare name in an isolated runtime (python -I): the standard library only at
the top. Measured in training/runs/passage-20261228.
"""
from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections import defaultdict

logger = logging.getLogger(__name__)

VERSION = 2  # what /health says under "named", and what the wrapper asks for
# (judge profile, adapter SHA-256) -> the probability such a reading needs, never counted as the closest: a logit of 2.2
# with a word in common, else 3.2. Any other judge: not measured, not asked.
CUT = {("instinct-2b-int8", "3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2"): .40,
    ("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4"): 0.4,
    ("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4 long"): 0.0815,
    ("instinct-4b-int4", "e52497cb8986e54be885cf4b355c2ca9c535a8349f8c9f7246495430d95b91eb"): math.inf}  # looked up for its pool alone: chosen.py
MOST = 4  # facts read for a message, those whose name the fewest carry first
CHARS = 300  # characters of the message a fact is read with; whole sentences, the one that says the name at the least
NAME_DF, PHRASE_DF = 20, 3  # facts of the store that may carry a name (more: it points to none of them), a whole keyword
_KW = "keywords: "  # the base's marker line in a fact's tags (managed_server.judge_doc)

_LATIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+#/-]*[A-Za-z0-9+#]|[A-Za-z0-9]")
_HAN = re.compile(r"[\u3400-\u9fff]")
_JOINS = frozenset("的了在从到把被和与跟是不没也就都要会能这那哪个几各每再又还吗呢吧啊着过得地按给让对向由或且及其之于以上下里很更最只已先后时有无为做用找看"
                   "一二两三四五六七八九十完掉太变慢快停坏旧整待")  # a Chinese name does not run over one of these
_AMOUNT, _NUMBER = re.compile(r"\d+(?:\.\d+)?[a-z]{0,3}"), re.compile(r"\d{3,5}")
_NOT_WHICH = re.compile(r"(?:19|20)\d\d|\d+00|0\d+")  # a year, a round number
_MANY = re.compile(r"[元块字条个页行秒分天年月日号人次倍度点米克件张份种句词位]|\s[元块字条页行秒米克件张份次倍度]")  # after a number: how many
_OPENS = re.compile(r"(?:^|[.!?:。！？：])\s*[\"'(\[]*$")  # a capital here says nothing
_RUN = re.compile(r"[a-z0-9]+")
_WORD = frozenset("abcdefghijklmnopqrstuvwxyz0123456789")


class Names:
    """What is a name in a text, by *encode*(text) -> the spans [(start, end), ...] of the judge's vocabulary."""

    def __init__(self, encode):
        self.encode, self._ordinary = encode, {}

    def ordinary(self, word: str) -> bool:
        if word not in self._ordinary:
            forms = (word, word.lower(), " " + word, " " + word.lower())
            self._ordinary[word] = any(len(self.encode(form)) == 1 for form in forms)
        return self._ordinary[word]

    def _latin(self, text: str) -> set[str]:
        """Names in a Latin script and numbers that are names: a compound (lab-a6000-48g) and each of its parts."""
        out, chinese = set(), bool(_HAN.search(text))
        for m in _LATIN.finditer(text):
            opens = bool(_OPENS.search(text[:m.start()]))
            for word in {m.group(), *re.split(r"[_.+#/-]+", m.group())}:
                low = word.lower()
                if len(low) < 2:
                    continue
                if _AMOUNT.fullmatch(low):  # 30s, 10gb, 2026, 500 are how much and when; 3080 is a name
                    if (_NUMBER.fullmatch(low) and not _NOT_WHICH.fullmatch(low)
                            and not _MANY.match(text, m.end())):
                        out.add(low)
                elif re.search(r"\d", low):
                    if len(low) > 2 and re.search(r"[a-z]", low):
                        out.add(low)
                elif not low.isalpha():  # a compound: config.yaml
                    out.add(low)
                elif (len(self.encode(word)) > 1 and (chinese or not self.ordinary(word))
                      or word[0].isupper() and (chinese or not opens) and len(low) > 2):
                    out.add(low)
        return out

    def _chinese(self, text: str) -> set[str]:
        """Runs of two to four Chinese characters that the vocabulary has no word for."""
        alone = {a for a, b in self.encode(text) if b - a == 1}
        out, run = set(), ""
        for i, c in enumerate(text + " "):
            if i in alone and _HAN.match(c) and c not in _JOINS:
                run += c
                continue
            if 2 <= len(run) <= 4:
                out.add(run)
            run = ""
        return out

    def of(self, parts) -> tuple[frozenset, frozenset]:
        """(The names in a fact's title and keywords, its keywords that say something only as a whole)."""
        names, phrases = set(), set()
        for text in parts:
            names |= self._latin(text) | self._chinese(text)
            if len(text) > 3 and len(self.encode(text)) > 1:
                phrases.add(text.casefold())
        return frozenset(names), frozenset(phrases - names)


def keywords(tags: str) -> list[str]:
    """A fact's title and keywords, as the judge is given them."""
    tags = tags or ""
    line = tags[len(_KW):] if tags.startswith(_KW) else tags.rpartition("\n" + _KW)[2] if "\n" + _KW in tags else ""
    return [k for k in (" ".join(part.split()) for part in line.split(",")) if k]


def stands(name: str, low: str) -> bool:
    """Whether *name* stands in *low*, a text in small letters: Chinese as it is, anything else as a word of its own or
    a part of a compound, a number not where it is an amount."""
    if _HAN.search(name):
        return name in low
    at = low.find(name)  # no pattern: one is compiled for every name that begins like a word of the message
    while at >= 0:
        end = at + len(name)
        if (low[at - 1:at] not in _WORD and low[end:end + 1] not in _WORD
                and not (name.isdigit() and _MANY.match(low, end))):
            return True
        at = low.find(name, at + 1)
    return False


class Index:
    """The names of a store's facts. What a fact's keywords say is worked out once, whatever else changes."""

    def __init__(self, encode):
        self._names, self._of, self._key, self._lock = Names(encode), {}, None, threading.Lock()
        self._facts, self._first, self._all, self._carried = {}, {}, set(), {}  # _carried: the names of the store in a fact

    @staticmethod
    def _by_start(names) -> dict:
        """The names by what a text must have for one to stand in it: its first word, its first two characters."""
        first = defaultdict(set)
        for name in names:
            run = _RUN.match(name)
            first[run.group() if run else name[:2]].add(name)
        return first

    @staticmethod
    def _said(first: dict, low: str) -> set[str]:
        starts = {*_RUN.findall(low), *(low[i:i + 2] for i in range(len(low) - 1))}
        return {w for start in starts for w in first.get(start, ()) if stands(w, low)}

    def _refresh(self, facts: list) -> None:
        key = hash(tuple((f["fact_id"], f.get("tags")) for f in facts))
        if key == self._key:
            return
        said = {f["fact_id"]: f.get("tags") or "" for f in facts}
        self._of = {tags: self._of.get(tags) or self._names.of(keywords(tags)) for tags in set(said.values())}
        names, known = {w for some, _ in self._of.values() for w in some}, self._all
        every, new = self._by_start(names), self._by_start(names - known)  # a fact seen before is only asked for new names
        self._carried = {tags: self._carried.get(tags, set()) & names | self._said(
            new if tags in self._carried else every, " , ".join(keywords(tags)).casefold()) for tags in self._of}
        by = defaultdict(list)
        for fact, tags in said.items():
            for w in self._carried[tags] | self._of[tags][1]:
                by[w].append(fact)
        by = {w: some for w, some in by.items() if len(some) <= (NAME_DF if w in names else PHRASE_DF)}
        self._facts, self._first, self._all, self._key = by, self._by_start(by), names, key

    def hits(self, facts: list, sentences: list, skip=(), *, wait: bool = True) -> dict:
        """{fact id: [(how many facts carry the name, the sentence that says it, the name), ...]}, without *skip*.
        Not *wait*: nothing, while the names of a whole store are still being worked out."""
        if not self._lock.acquire(blocking=wait):
            return {}
        try:
            if not wait and self._key is None:
                return {}
            self._refresh(facts)
            skip, out = set(skip), defaultdict(list)
            for at, sentence in enumerate(sentences):
                for name in self._said(self._first, " ".join(sentence.casefold().split())):
                    for fact in self._facts[name]:
                        if fact not in skip:
                            out[fact].append((len(self._facts[name]), at, name))
            return dict(out)
        finally:
            self._lock.release()


def pick(hits: dict, cos, most: int = MOST) -> list[tuple]:
    """Of the facts whose name a sentence says, which are read, and with which sentence: [(fact id, sentence, name)].
    *cos*(sentence, fact id): how close they are, None where the fact has no vector."""
    some = []
    for fact, said in hits.items():
        found = [(count, -near, at, name) for count, at, name in said if (near := cos(at, fact)) is not None]
        if found:  # the name that the fewest facts carry, then the closest sentence that says it
            count, near, at, name = min(found)
            some.append((count, near, at, fact, name))
    return [(fact, at, name) for _, _, at, fact, name in sorted(some)[:most]]


def groups(names: tuple, hits: dict, by_id: dict, near, read: set) -> list[tuple]:
    """Which facts are read with which text of *names* (the sentences, their texts, what to leave out, how many):
    [(the text's index, [facts])]. Not a fact in *read*, {(text, fact id)}, with the same words: the whole of a short
    message, a sentence that nothing follows."""
    _, texts, _, most = names
    fresh = {i: some for i, said in hits.items() if (some := [s for s in said if (texts[s[1]], i) not in read])}
    out = defaultdict(list)
    for fact, at, _ in pick(fresh, near, most):
        out[at].append(by_id[fact])
    return sorted(out.items())


def passage(cut: list, at: int) -> str:
    """The sentence *at* and what follows it, whole sentences up to CHARS characters, put together as pieces.lookups
    puts two in a row together; that sentence at the least."""
    out = cut[at]
    for part in cut[at + 1:]:
        more = out + (" " if out[-1].isascii() else "") + part
        if len(more) > CHARS:
            break
        out = more
    return out


def wanted(asked: dict | None) -> tuple | None:
    """What a /judge request says of names: (the sentences, their texts, what to leave out, how many). None where it says
    nothing, or more than there may be: the rest of the request is read all the same."""
    try:
        sentences, texts = ([str(q) for q in asked[name]] for name in ("sentences", "texts"))
        skip, most = {int(i) for i in asked.get("skip") or ()}, int(asked["k"])
    except (KeyError, TypeError, ValueError):
        return None
    return (sentences, texts, skip, most) if 0 < len(sentences) == len(texts) <= 32 and 0 < most <= 5 else None


def health(state: dict, profile) -> dict:
    ready = (state.get("judge") is not None and state.get("device") == "cuda"
             and (profile, state.get("judge_adapter_sha256")) in CUT)
    return {"named": VERSION if ready else 0}


def asked(provider, message: str, at: tuple, health_info: dict) -> dict:
    """What the /judge request says of the sentences of *message*, for the names in them to be looked up and read in the
    same pass: nothing to a judge not measured with it, nor a moment after a slow one. *at*: the session's key and the
    turn, for what a turn before gave is not read again."""
    from . import pieces

    judge = (health_info.get("judge_profile"), health_info.get("judge_adapter_sha256"))
    if not message or judge not in CUT or health_info.get("named") != VERSION or time.monotonic() < provider._judge_slow:
        return {}
    cut = pieces.split(message)
    some = [(sentence, text) for i, sentence in enumerate(cut) if provider._asks(text := passage(cut, i))]
    if not some:
        return {}
    key, turn = at
    lately = sorted(i for (i, _), when in provider._injected.get(key, {}).items() if turn - when <= provider._repeat_turns)
    return {"named": {"sentences": [s for s, _ in some], "texts": [t for _, t in some], "skip": lately, "k": MOST}}


def added(provider, shown: list, fact, fits, identity: dict, names: dict, rows) -> list[int]:
    """The facts that the names in a message bring beside the ones *shown*, best first. *names*: what asked() said;
    *rows*: the judge's for it, None where it did not read any; *fact*, *fits*: as for pieces.added. Any failure adds
    nothing."""
    from agents_memory_ledger import lifecycle

    from . import judged_recall

    judge, found = (identity.get("judge_profile"), identity.get("judge_adapter_sha256")), {}
    room = provider._sem_total_cap - len(shown)
    if judge not in CUT or room <= 0:
        return []
    try:
        for row in rows or ():
            text, fact_id, strict = names["named"]["texts"][row["query"]], row["fact_id"], row["strict"]
            f = None if fact_id in shown or not math.isfinite(strict) else fact(fact_id)
            if not f:
                continue
            words = bool(provider._retriever.relevant(text, [f], provider._min_coverage))
            p = judged_recall.probability(strict, words, False, judge)
            if p >= CUT[judge] and fits(text, f, strict):
                found[fact_id] = p
        return sorted(found, key=lambda i: (-found[i], i))[:room]
    except Exception as e:  # noqa: BLE001 - what the message has stands
        logger.debug("holographic-semantic: names not looked up (%s)", lifecycle.failed(e))
        return []
