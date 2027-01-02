"""The end of the agent's last reply, for a message that means nothing without it: "the second one then", "就按你说的改".

The judge reads such a message as asking for nothing, and gives it nothing. So the message is looked up twice, alone as
ever and after the agent's words, and a fact the second lookup finds joins only where those words brought it nearer to
the message by cosine and the judge is more sure than it has to be of a message alone. What the message finds alone
stays: read only after an unrelated reply, 71 of 523 facts that questions standing alone had got were lost.

Measured 2026-12-24 (training/runs/context-20261224) on messages by two makers, played after the one before them as they
came: a needed fact is in the agent's hands 67 -> 82 times of 100 and 18 -> 23 of 31, wrong ones 16 -> 17. After an
unrelated reply nothing changes.
"""
from __future__ import annotations

import logging
import math
import re
import time
import unicodedata

from agents_memory_ledger import lifecycle, user_input
from agents_memory_ledger.engine.holographic import screen, text as _text

from . import judged_recall

logger = logging.getLogger(__name__)

# (judge profile, adapter SHA-256) -> the probability a reading after the agent's words needs. Any other judge: not measured, not asked.
CUT = {("instinct-2b-int8", "3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2"): .40,
    ("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4"): 0.3819,
    ("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4 long"): 0.251,
    ("instinct-4b-int4", "e52497cb8986e54be885cf4b355c2ca9c535a8349f8c9f7246495430d95b91eb"): math.inf}  # read behind the reply as a whole: chosen.py
# How much closer by cosine the agent's words have to bring a fact. At 0 an unrelated reply brings 480 messages 8 wrong ones,
# here 1; at .04 three more right ones join on 626 messages and two wrong ones, and half a pair more is read for each.
NEARER = .08
CLOSEST = 2  # facts read after the agent's words, the closest: of 28 right ones that joined, 26 were the closest and 2 the next
MOST = 400  # characters of the reply, from both ends
# A fact given on less than WEAK by the message alone is taken back where its logit after the agent's words is under LOW, if
# the message is as NEAR to those words by cosine as one that answers them: half of the talks' are over .61, and of messages
# put after another agent's words one in twenty is over .515. Behind such, right facts read low too: at .50 four sets of
# questions asked behind an unrelated reply lost 3 of 2,227 right facts and 4 of 303 wrong ones, at .55 none and 1.
WEAK, LOW, NEAR = .50, -4.0, .55
# (judge profile, adapter SHA-256) -> its own WEAK and LOW, where they were picked anew with it.
AGAIN: dict[tuple, tuple[float, float]] = {("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4"): (0.5343, -1.75),
    ("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4 long"): (0.3345, -5.25)}
WAITS = 12.0  # seconds without that second look once one failed
_MARK = re.compile(r"<\|[^<>|\s]{1,40}\|>")  # "<|im_end|>": the judge's tokenizer would take it for the end of what it reads
# The words that name nothing else, wherever in a long reply they are: a "token" or "key" there is mostly code's.
_ONLY = (r"pass(?:word|phrase|code|wd\b)|\bpwd\b|(?-i:\bPIN\b)|(?:verification|security|one[- ]time|login|recovery|confirmation|access|unlock) code"
         r"|(?:seed|recovery) phrase|\botp\b|authenticator|\bcv[cv]|密[码碼匙]|口令|[验驗][证證][码碼]|(?:登[录陆]|安全|校[验驗]|[动動][态態]|恢[复復])[码碼]|助[记記][词詞]")
_PASSWORD = re.compile(_ONLY, re.IGNORECASE)
_CREDENTIAL = re.compile(screen._CREDENTIAL_WORD + r"|client secret|" + _ONLY, re.IGNORECASE)
# a sentence ends with its line, or at a stop that is not inside a name ("deploy.sh"), and asks where it is a question or says what to do with it
_SENTENCE = re.compile(r"(?<=\n)|(?<=[.!?。！？])(?=\s|[^\x00-\x7f]|$)")
_ASKS = re.compile(
    r"[?？]\s*$|[发發](?:送|[给給]|我|[来來]|[过過]|一下|到)|[贴貼]|填(?!充)|(?:[请請你].{0,4}|再|重新)[输輸]入|[请請你].{0,6}提供"
    r"|(?<!不)(?<!无)(?:我|你|[还還]|就|只|先)需要|[给給]我|告[诉訴]"
    r"|\b(?:send|paste|give|enter|provide|share|tell|(?:could|can|may) i have|what is|what's|i(?:'d)? want|type (?:it|in|your))\b"
    r"|\b(?:i|we|still|also|you)(?:'ll| will| do)? (?:just |still |also |only )?need\b", re.IGNORECASE)
# what no one types for anything else, once a token or a key was named: long, one word, letters and digits
_LONG = re.compile(r"(?=[!-~]*\d)(?=[!-~]*[A-Za-z])[A-Za-z0-9._~+=-]{16,}")
_LONGEST = 4096  # characters of what someone hands over, in one word
_RUN, _VALUE = re.compile(r"[!-~]{3,}"), re.compile(r"\d|(?<=.)[#$%^&*@!~+=]")  # "482", "Zk8mQ2vx", "hunter#two"


def plain(text: str) -> str:
    """*text* as the judge may read it, half an emoji a host cut in two as "?"."""
    return _MARK.sub(" ", text).encode("utf-8", "replace").decode()


def kept(reply: str) -> str:
    """What is looked up with the message: the reply's beginning and end on one line."""
    return " ".join(user_input.ends(plain(reply), MOST).split())


def wants(reply: str) -> int:
    """How far an agent's reply may be after a credential: 3 where it asks for one at its beginning or its end, or names a
    password in its last sentence; 2 where it speaks of a password at all; 1 where it names a token or a key, which a reply
    does in passing, about code; else 0."""
    parts = [part for part in _SENTENCE.split(user_input.ends(reply, MOST)) if re.search(r"\w", part)]
    if parts and _PASSWORD.search(parts[-1]) or any(_CREDENTIAL.search(part) and _ASKS.search(part) for part in parts):
        return 3
    return 2 if _PASSWORD.search(reply) else int(bool(_CREDENTIAL.search(reply)))


def hands_over(message: str, reply: str, wanted: int = 0) -> bool:
    """Whether a message may be the credential the reply asked for: "the admin password?", and then "hunter2". After a reply
    that asks (wants; *wanted*: as the whole of it did, where not all of it was kept) any single word may be; after one that
    speaks of a password what looks like a value, in a short message or as all of one; after one that names a token or a key
    what looks like nothing else."""
    if len(message) > _LONGEST or not (reply or wanted):
        return False
    wanted, said = max(wanted, wants(reply)), unicodedata.normalize("NFKC", message).strip()
    word = _RUN.fullmatch(said)
    return bool(word and (wanted == 3 or wanted and _LONG.fullmatch(said))
                or wanted > 1 and (word or len(said) <= 80) and any(map(_VALUE.search, _RUN.findall(said))))


def _judge(identity: dict) -> tuple:
    return identity.get("judge_profile"), identity.get("judge_adapter_sha256")


def _cut(identity: dict) -> float | None:
    return CUT.get(_judge(identity))


def leans(message: str) -> bool:
    """Whether a message may mean something behind a reply: not a thank-you, nor a mere "?"."""
    return bool(re.search(r"\w", message)) and not _text.is_greeting(message)


def asked(reply: str, health: dict, seen=()) -> dict:
    """What a request to the judge says of the *reply*, by the sidecar's *health*: nothing to a judge, or with an
    embedder, that was not measured. *seen*: the facts the session was told or read in its last turns, not to be read again."""
    if not reply or _cut(health) is None or (health.get("model") or "bge-m3") != "bge-m3":
        return {}
    return {"before": reply, "nearer": NEARER, "behind": CLOSEST, "seen": sorted(seen)}


def weak(provider, shown: list, rows: list, words: set, beside: tuple, fact, identity: dict) -> list[int]:
    """Those of the facts *shown* for the whole message that the judge was not sure of: read under WEAK there (*rows*,
    *words*: as in judged_recall.decide), and in no sentence of it above that (*beside*: texts and the rows for them)."""
    sure = AGAIN.get(_judge(identity), (WEAK, LOW))[0]
    judge = _judge(identity)
    odds = {row["fact_id"]: judged_recall.probability(row["strict"], row["fact_id"] in words, row.get("rank") == 0, judge)
            for row in rows if "strict" in row}
    some = [i for i in shown if odds.get(i, 1.0) < sure]
    for texts, read in beside if some else ():
        for row in read or ():
            if row["fact_id"] in some and judged_recall.probability(row["strict"], bool(provider._retriever.relevant(
                    texts[row["query"]], [fact(row["fact_id"])], provider._min_coverage)), row["rank"] == 0, judge) >= sure:
                some.remove(row["fact_id"])
    return some


def doubted(provider, message: str, weakly, near, identity: dict, seconds: float) -> set[int]:
    """Which of the facts that *weakly* gives (weak), read so by the message alone, the judge finds beside the point once it
    reads them after the agent's words: a short message may mean anything, and its closest fact is given on little. One
    more request, for those facts alone. *near*: the sidecar's word of how close the message is to the agent's words.
    Without it, from a judge that took over half its time already or gave no second look a moment ago, and after any
    failure: none."""
    held = getattr(provider._turn, "before", None)
    if not (held and isinstance(near, float) and near >= NEAR and _cut(identity) is not None
            and time.monotonic() >= max(provider._judge_slow, provider._no_second_look) and seconds >= .15):
        return set()
    try:
        some = weakly()
        if not some:
            return set()
        with provider.waiting():
            answer = (provider.transport or provider._request)("/judge", {
                "query": f"{held[0]}\n{message}", "ids": some, "k": 0, "min_trust": provider._sem_min_trust,
                "scores_only": True}, seconds)
        return {row["fact_id"] for row in answer["facts"] if row["strict"] < AGAIN.get(_judge(identity), (WEAK, LOW))[1]} & set(some)
    except Exception as e:  # noqa: BLE001 - what the message found alone stands
        provider._no_second_look = time.monotonic() + WAITS
        logger.debug("holographic-semantic: no second look after the agent's words (%s)", lifecycle.failed(e))
        return set()


def added(provider, message: str, shown: list, fact, fits, identity: dict, rows) -> list[int]:
    """The facts among *rows*, the judge's readings after the agent's words, that join the ones *shown*, best first. The
    base's checks read the *message* alone. Any failure adds nothing."""
    cut, room = _cut(identity), provider._sem_total_cap - len(shown)
    if cut is None or room <= 0 or not rows:
        return []
    try:
        best: dict[int, float] = {}
        judge = identity.get("judge_profile"), identity.get("judge_adapter_sha256")
        top = max((row["strict"] for row in rows if math.isfinite(row["strict"])), default=0.0)
        for row in rows:
            fact_id, strict = row["fact_id"], row["strict"]
            f = None if fact_id in shown or not math.isfinite(strict) else fact(fact_id)
            if not f or judged_recall.far_behind(judge, strict, top, row["rank"] == 0):
                continue
            words = bool(provider._retriever.relevant(message, [f], provider._min_coverage))
            p = judged_recall.probability(strict, words, row["rank"] == 0, judge)
            if p >= cut and fits(message, f, strict):
                best[fact_id] = p
        return sorted(best, key=lambda i: (-best[i], i))[:room]
    except Exception as e:  # noqa: BLE001 - what the message found alone stands
        logger.debug("holographic-semantic: nothing after the agent's words (%s)", lifecycle.failed(e))
        return []
