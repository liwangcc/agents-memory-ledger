"""A small model picks, a larger one decides: the whole way of the judge instinct-4b-int4, for a message and for what the
agent does with it.

The pool is what the 2B would read (the block, the closest facts, the closest to a sentence, those whose name is said, those
behind the agent's last reply) and the NEAREST by cosine: to the message, or to the reply and the message together where
there is a reply. A store of more than WIDE facts adds the WIDE closest to any part of the message (_views). hs-rerank-1
orders it: each fact by the better of two readings, with the message alone and behind the reply. In a store of more than
WIDE facts the 4B then looks at the first of that order itself, more of them the more facts there are (Rule.looked), at how
each begins (_begins) and its keywords, the title among them. What it likes best there is read whole, behind the first of
hs (Rule.kept), which are in any case: of what was needed, hs had 235 in its first eight, and 322 are in these, with 40
looked at. Before such a look hs reads each fact once, behind the reply, and of a long message its two ends (_ends): as
good for the first 30, 40 and 60, and a quarter of its work where the message is long. A long message leaves room
for fewer (Rule.tokens, for the time it takes is that of its tokens): 304 out of 30 and 291 out of 20 where it was 316 out of
40, and with fewer than LEAST there is no such look. Instinct 4B reads the first of the
order (Rule.picked, and fewer in a small store) whole, each once, with the whole message behind the reply, and nothing but these readings counts: the
best one has a bar of its own, the next two a higher one, whatever the length of the message, the words it shares with a
fact, or the names in it. The bars are others in a store of more than WIDE facts (Rule.wide), and for a message whose host
did not hand in what its agent said last, where there was a message before (Rule.unheard, which goes first): it is read as
if it stood alone, and may answer something. A fact that a turn before gave keeps its place among the three, and is not given again. Where it
gives one or two and the rule has a bar for it (Rule.hop; the one in use has none), the service looks for what they lead to
by rare words (judged_recall.py), and the 4B reads the first HOPS of those behind the message and them, for the places left.

While the agent acts the same is done with the act in the place of the message, and the message in that of the reply: the
pool is the ACTS_NEAREST to the act, the NEAREST to the message and the act together, and what was looked through for the
message, where the service still has that. The 4B reads the first STEP of the order of hs that the session was not given
yet, with no short look before, and the bar is higher once the turn has a fact in hand. After a message that nothing came
near (Rule.still) no act is looked up, which saves the 4B the time: on one set it was 7 messages, whose acts had given nothing,
right or wrong.

All that is read for one request has one question, which one_pass.py reads once (together). The sidecar reads for one request at a
time (entered), and the service gives each the seconds that its client allows (left): one that was not read for want of time
or of room on the card says "busy", is looked up again after a tool, and holds back nobody else.

A search that the agent asks for is a message without a reply. The names of the other facts behind it (name_list.py) come in
the order of hs, which reads as much of the store for them as it can in FIT seconds, the closest first (ranked).

RULES holds what was measured: the bars belong to one packed 4B (training/pack_instinct.py) and the hs that picks for it,
both. managed_server.py imports this file by its bare name in an isolated runtime (python -I): the standard library only at the top.
"""
from __future__ import annotations

import contextlib
import functools
import itertools
import math
import random
import threading
import time
from typing import NamedTuple

PROFILE = "instinct-4b-int4"


class Rule(NamedTuple):
    """What a reading has to be over."""
    first: float  # the best one of a message, but for those of wide and unheard
    later: float  # its next ones
    act: float  # the best one of an act, in a turn that has no fact yet
    acts: float  # the next ones, and all in a turn that has one
    hop: float = math.inf  # one that those given lead to; math.inf: nothing is looked for
    names: bool = False  # whether the 4B is told, behind the message, what the first NAMED are called (_named)
    picked: int = 8  # how many facts it reads whole for a message, in a store of FEW or more (read_whole)
    still: float = -3.0  # the best one of a message under this: its acts are not looked up; -math.inf: they always are
    looked: int = 40  # the most of the order of hs that the 4B has a short look at, in a store of more than WIDE; 0: none
    tau: float = 80.0  # how soon a growing store comes near that: 63 % of it with so many facts (look_at). With 150 a store
    # of 88 facts lost 15 of the 180 that were needed, with 80 it lost 2
    kept: int = 2  # how many of the first of hs are read whole whatever that look says
    tokens: int = 3200  # the most that look may read, the message among them: fewer facts behind a long one (_room)
    wide: tuple | None = None  # (first, later) in a store of more than WIDE facts; None: the same
    unheard: tuple | None = None  # (first, later) where the host left out the reply that a message answers; it goes before wide


# hs-rerank-1 taught on this project's own pairs, 2027-01-01
TAUGHT = {
    "config.json": "af1c41c8b18e244a7f0b9b301f94673de1527a1f9066979144bd3f922013b274",
    "model.safetensors": "1b5af9da27002fa1abf385ea1edfea6bf75dcf7c91be236dea0cf17fe19620fb",
    "tokenizer_config.json": "02055b886266b1a475bc324da83e273fe96e4974002f9d970f26e94aa73e5885",
    "tokenizer.json": "6f714ec2039a33e3139628a12a155780499a1d5f86797d7c972fe411426e270d",
}
# (SHA-256 of the packed 4B, which is what judge_adapter_sha256 says; SHA-256 of the weights of the hs that picks). The
# first is also in instinct.py, judged_recall.py, acting.py, pieces.py, named.py and said_before.py: "pack_instinct.py pin"
# puts a new one in all of them, and the bars stay as they are here
RULES = {("e52497cb8986e54be885cf4b355c2ca9c535a8349f8c9f7246495430d95b91eb", TAUGHT["model.safetensors"]): Rule(.5, 2.0, 1.25, 2.0, wide=(1.0, 2.0), unheard=(2.0, 2.25))}
ADAPTERS = {adapter for adapter, _ in RULES}
MOST, NAMED, STEP, HOPS, LEAST = 3, 8, 5, 3, 16
NEAREST, ACTS_NEAREST, WIDE, FEW, START = 15, 40, 60, 20, 45
CHARS = 3000  # of a message, from both ends; the longest it was counted with had 1,186
_ROOM = 15_000  # characters of a batch of hs; twice as many are no quicker, and with a long message take 420 MiB more
# How long the service waits for it, and how much of that it may take before it is left alone for a moment (_judge_slow): more than it
# needs, for a message that gets nothing is worse than a second more, and less than the 7 a host allows. sidecar.INSTINCT_4B_FLOOR_MS
# is the same for the doctor
SECONDS, SLOW = 5.0, .85
FIT, CHUNK = 1.5, 128  # seconds of hs for the names behind a search, and how many facts it reads at a time
SPARE = .5  # seconds: with less time than that left, the sidecar begins nothing more of a reading


# -- in the service ---------------------------------------------------------------------------------------------------

def _on(health: dict) -> bool:
    return health.get("judge_profile") == PROFILE and health.get("judge_adapter_sha256") in ADAPTERS


def _text(message: str) -> str:
    from agents_memory_ledger import user_input

    from . import said_before

    return said_before.plain(user_input.ends(message, CHARS))


def asked(health: dict, message: str, after: dict) -> dict:
    """What the /judge request for a message says instead, by the sidecar's *health*: nothing for any other judge. *after*: what it
    says of the reply, where there is one."""
    if not _on(health):
        return {}
    near = {"k": 5, "nearer": -2.0, "behind": NEAREST} if after else {"k": NEAREST}  # 5: as many as the 2B reads beside them
    return {"choose": True, "message": _text(message), **near}


def patience(health: dict, seconds: float) -> tuple:
    """(How long to wait for the judge, which part of the wait is slow): what any other has is *seconds* and the half."""
    return (SECONDS, SLOW) if _on(health) else (seconds, .5)


def ordering(health: dict, query: str) -> dict:
    """What the /candidates request for the names behind a search says beside the *query*: nothing for any other judge."""
    return {"fit": FIT, "message": _text(query)} if _on(health) else {}


def step(health: dict, reply: str, message: str, pool, held: bool, seen) -> dict:
    """The same for what the agent does: behind the whole *message*, and that behind the *reply* it answers. *pool*: the facts
    looked through for the message; *held*: whether the turn has a fact in hand; *seen*: all that are not to be read again."""
    return {"choose": True, "before": _text(message), "reply": reply, "ids": list(pool), "behind": ACTS_NEAREST, "seen": [],
            "had": sorted(seen), "held": held} if _on(health) else {}


def led_to(answer: dict, told: dict) -> dict:
    """How _two_hop_expand is to look for what the facts given for a message lead to, by the sidecar's *answer* to what it was
    *told*; nothing where its rule has no bar for them."""
    if "hop" not in answer:
        return {}
    return {"query": "\n".join(filter(None, (told.get("before"), told["message"]))), "cap": MOST, "most": HOPS,
            "pick": functools.partial(_over, float(answer["hop"]))}


# What holds for one recall of the 4B's: until when its client waits for it (Service._until), whether its host left out
# the reply that the message answers ("unheard", by the host's adapter), and whether others are read for

_COUNT, _reading = threading.Lock(), [0]  # the requests of this process that the 4B reads for, or that wait for it


def reads(provider) -> bool:
    """Whether the 4B is what the sidecar reads with, as it was last seen: nothing of this is for any other judge."""
    return _on(provider._judge_health or {})


def allow(provider, until: float | None, unheard: bool = False) -> None:
    """What this thread asks the sidecar next is worth waiting for *until* then (time.monotonic()); None: as long as it takes.
    *unheard*: it is for a message whose host left out that it answers something."""
    provider._turn.until, provider._turn.unheard = until, unheard


def left(provider, seconds: float) -> float:
    """Of *seconds* for a request, as many as its client waits for."""
    until = getattr(provider._turn, "until", None) if reads(provider) else None
    if until is not None and (seconds := min(seconds, until - time.monotonic())) <= 0:
        raise _unread("no time left")
    return seconds


def sent(provider, route: str, body: dict | None, timeout: float) -> dict:
    """A request of the engine's to its sidecar. One that the 4B is to read for says how long it is waited for ("left")."""
    send = provider.transport or provider._request
    timeout, whole = timeout if route == "/health" else left(provider, timeout), timeout
    if not (body or {}).get("choose"):
        return send(route, body, timeout)
    more = {"left": round(timeout, 3), **({"unheard": True} if getattr(provider._turn, "unheard", False) else {})}
    with _COUNT:
        others, _reading[0] = _reading[0], _reading[0] + 1
    try:
        answer = send(route, {**body, **more}, timeout)
    except TimeoutError as e:
        raise (_unread("others were read for") if others or timeout < whole * SLOW else e) from None
    finally:
        with _COUNT:
            _reading[0] -= 1
    if answer.get("busy"):
        raise _unread("the sidecar had no time for it, or no room")
    return answer


def _unread(why: str) -> TimeoutError:
    e = TimeoutError(why)
    e.unread = True
    return e


def unread(e: Exception) -> bool:
    """Whether a request failed for want of time or room, and not because the judge is slow or broken: the message is looked up
    again after a tool (turn_recall.Late), and nobody else's is held back for it."""
    return getattr(e, "unread", False)


def taken_back(provider, session_id: str, window: list) -> None:
    """What was found when its client waited no longer was not given: the session has its *window* (repeat_window) of before."""
    held, known = provider._injected.get(provider._presence_key(session_id), {}), {(fact, digest) for fact, digest, _ in window}
    for rev in [rev for rev in held if rev not in known]:
        del held[rev]


def given(answer: dict, allowed) -> list:
    """The ids of what the sidecar's *answer* gives, best first, of the facts that are *allowed*: one that recall never shows
    takes neither a place nor the lower bar of the best."""
    return give([row for row in answer["chosen"] if allowed(row["fact_id"])], *answer["bars"])


def laid_out(provider, answer: dict, told: dict, fact, fits, left, **turn) -> list:
    """The ids of the facts that the sidecar's *answer* gives for a message, for the engine's layout. *fact*, *fits*: its own;
    *left()*: the seconds there still are."""
    best = given(answer, lambda i: (f := fact(i)) and provider._recallable(f))
    shown, hop = [i for i in best if fits(fact(i))], led_to(answer, told)
    if provider._two_hop and hop and best and left() >= 0.15:
        shown += provider._two_hop_expand(shown=best, fact=fact, timeout=left(), **hop, **turn)
    provider._turn.looked = {"pool": tuple(answer.get("pool") or ()), "still": answer.get("still") is True}
    return shown


def _over(bar: float, rows: list, *, limit: int, addable) -> list:
    """judged_recall.two_hop_pick with a bar of its own: which is pinned, and the 2B's."""
    best = sorted((row for row in rows if bar < row["strict"] < math.inf and addable(row["fact_id"])), key=lambda row: -row["strict"])
    return [row["fact_id"] for row in best[:limit]]


# -- in the sidecar ---------------------------------------------------------------------------------------------------

class Unfit(ValueError):
    """What is set cannot work: its words are for the log, and name no file and no fact."""


def load(directory: str, adapter: str):
    """The hs that picks for the 4B *adapter*, on the card, with its rule; its vocabulary (five sixths of it) in RAM."""
    from instinct import HostLookup
    from wide_judge import CrossEncoder

    hs = CrossEncoder(directory, "cuda", TAUGHT)
    if (adapter, hs.weights) not in RULES:
        raise Unfit("models.reranker.wide_hs is the public hs-rerank-1: Instinct 4B needs the one that was taught for it")
    hs.rule = RULES[adapter, hs.weights]
    table = hs.model.model.embeddings
    table.tok_embeddings = HostLookup(table.tok_embeddings)
    _fits(hs, ["warmup"], ["warmup"])
    return hs


def _fits(hs, texts: list, docs: list) -> list:
    """How well each of *docs* fits, by the one of *texts* it fits best. In BF16, as it was counted."""
    import torch

    pairs = sorted(((text, doc, at) for at, doc in enumerate(docs) for text in texts), key=lambda p: len(p[0]) + len(p[1]))
    step_, best = max(1, _ROOM // max(1, len(pairs[-1][0]) + len(pairs[-1][1]))), [float("-inf")] * len(docs)
    with torch.inference_mode(), torch.autocast(hs.device, torch.bfloat16):
        for i in range(0, len(pairs), step_):
            some = pairs[i:i + step_]
            tokens = hs.tokenizer([p[0] for p in some], [p[1] for p in some], padding=True, truncation=True, max_length=4096,
                                  return_tensors="pt").to(hs.device)
            for (_, _, at), score in zip(some, hs.model(**tokens).logits[:, 0].float().tolist(), strict=True):
                best[at] = max(best[at], score)
    return best


def _ends(text: str, before: str) -> str:
    """What hs reads of a message before the 4B's short look: to the letter as it was counted with (hs_cheap.py, whole600)."""
    cut = text if len(text) <= 600 else f"{text[:400]}\n{text[-200:]}"
    return f"{before[-300:]}\n{cut}" if before else cut


def _views(text: str, before: str) -> list:
    """The parts of a message that a fact may be close to: 400 characters each, and its beginning behind that of the reply."""
    parts = [text[at:at + 400] for at in range(0, max(1, len(text)), 400)][:8]
    return list(dict.fromkeys([*parts, " ".join(filter(None, (before[:400], text[:500])))]))


def _closest(server: dict, texts: list, facts: list, most: int) -> list:
    """The ids of the *most* of *facts* that are the closest to any of *texts*. Under LOCK."""
    import numpy as np

    held = [(f["fact_id"], vector) for f in facts if (vector := server["current_vector"](f)) is not None]
    if not held:
        return []
    cos = (np.stack([vector for _, vector in held]) @ server["_vectors"](texts).T).max(axis=1)
    return [held[n][0] for n in np.argsort(-cos, kind="stable")[:most]]


def gather(pool: list, groups: list) -> list:
    """In the place of managed_server._read_groups: takes down the facts that would be read, and reads nothing."""
    pool.extend(fact for _, some in groups for fact in some)
    return [[0.0] * len(some) for _, some in groups]


def _title(fact: dict) -> str:
    from named import keywords

    return (keywords(fact["tags"]) or [""])[0]


def _doc(fact: dict) -> str:
    """A fact as hs reads it."""
    return "\n".join(filter(None, [_title(fact), fact["content"]]))


def _begins(text: str) -> str:
    """How *text* begins, as wide as START Chinese characters: three letters, figures or marks of an alphabet are as wide as one.
    With as many letters as characters, the 4B found 158 of the 265 that it finds in the English of LoCoMo."""
    room = float(START)
    for n, c in enumerate(text):
        room -= 1 if ord(c) > 0x2E7F else 1 / 3
        if room < 0:
            return text[:n]
    return text


def _short(fact: dict) -> dict:
    """A fact as the 4B's short look reads it, to the letter as it was counted with: its title is
    the first of its keywords, and before its text too it picks 319 of what was needed in the place of 324."""
    return {"content": _begins(fact["content"] or ""), "tags": fact["tags"]}


def look_at(rule, count: int) -> int:
    """How many of the order of hs are looked through, in a store of *count* facts: the first of them (Rule.kept) are read whole
    in any case, and the 4B has a short look at the others."""
    return min(rule.looked, max(8, round(rule.looked * (1 - math.exp(-count / rule.tau))))) if count > WIDE else 0


def read_whole(rule, count: int) -> int:
    """How many facts it reads whole for a message, in a store of *count*."""
    return rule.picked if count >= FEW else min(rule.picked, 3 + count // 4)


def ranked(server: dict, text: str, found: list, seconds: float) -> list:
    """What POST /candidates says to a request with "fit": the facts *found*, which are the closest first, in the order in which hs
    has them fit *text*: as many as it reads in *seconds*, and the rest behind them as they were."""
    ends, by_id, fit = time.monotonic() + seconds, {f["fact_id"]: f for f in server["read_facts"]()}, []
    found = [f for f in found if f["fact_id"] in by_id]
    while len(fit) < len(found) and time.monotonic() < ends:
        docs = [_doc(by_id[f["fact_id"]]) for f in found[len(fit):len(fit) + CHUNK]]
        with server["LOCK"]:
            fit += _checked(_fits(server["STATE"]["picker"], [text], docs), len(docs))
        time.sleep(.002)  # a lock is not fair: a message that waits for it gets it now
    return [found[n] for n in sorted(range(len(fit)), key=lambda n: -fit[n])] + found[len(fit):]


def _room(server: dict, rule, query: str, docs: list) -> int:
    """How many of *docs*, in this order, the 4B has a short look at behind *query*; 0: so few, with those read in any case
    (Rule.kept), that it is not worth its time."""
    texts = [query, *(server["judge_doc"](doc["content"], doc["tags"]) + server["_JUDGE_TAIL"] for doc in docs)]
    used = itertools.accumulate(map(len, server["STATE"]["judge"][0](texts, add_special_tokens=False)["input_ids"]))
    most = sum(tokens <= rule.tokens for tokens in used) - 1
    return most if most + rule.kept >= min(LEAST, len(docs) + rule.kept) else 0


def _checked(values: list, count: int) -> list:
    """*values*, one that is no number as the least there is: its fact is left out, and the others are read."""
    if len(values) != count:
        raise ValueError("Bad readings")
    return [v if math.isfinite(v) else -math.inf for v in values]


_TURN = threading.Lock()  # one request is read for at a time, from its first vector to its last reading


def entered(asked: dict):
    """The sidecar's turn for a request with "choose", to be released: None where its sender waits no longer ("left", in
    seconds) by the time the others are done. It is told how long that took ("waited") and when to stop ("ends")."""
    came, seconds = time.monotonic(), float(asked.get("left", math.inf)) - SPARE
    if not _TURN.acquire(timeout=-1 if seconds == math.inf else max(0.0, seconds)):
        return None
    asked.update(ends=came + seconds, waited=round(time.monotonic() - came, 3))
    return _TURN


class _GivenUp(Exception):
    """This request is not read, and the next one is."""


def no_room(e: Exception) -> bool:
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e)


def _fitting(server: dict, read):
    """read(), or None where the card had no room for it: what PyTorch keeps is given back for what comes after."""
    try:
        return read()
    except Exception as e:
        if not no_room(e):
            raise
        server["log_failure"]("no room on the card for a reading", e)
    server["release"]()  # only here: the error held on to all that the reading had
    return None


def give(rows: list, first: float, later: float) -> list:
    """Which of the facts read, *rows*, are given: their ids, best first."""
    best = sorted(rows, key=lambda row: -row["strict"])[:MOST]
    return [row["fact_id"] for n, row in enumerate(best) if row["strict"] > (later if n else first)]


def _named(query: str, names: list) -> str:
    """*query* with the names of all that may be read on a last line, in an order that hangs on nothing but them and it: the
    same for each of its pairs, which one_pass.py then reads once, and no hint of what hs made of them."""
    names = sorted(name for some in names if (name := " ".join(some.split())[:60]))
    random.Random(f"names {query}").shuffle(names)
    return f"{query}\n<Candidates>: {'; '.join(names)}" if names else query


def answer(server: dict, asked: dict, pool: list, rows: list) -> dict:
    """What POST /judge says to a request with "choose", by managed_server's own functions (*server*, its globals): {facts: *rows*,
    which nobody read, chosen: the facts that the 4B read whole, in the order they were picked, each with its reading, bars: what
    the best of them has to be over, and the next ones (give), waited: the seconds that others were read for first; for a message
    also pool: the ids of *pool* and *rows*, still: whether nothing came near it, and hop: the bar for what those given lead to}.
    {busy: True} where time ran out, or the card had no room even for the eight that are read whole. An act comes with "held",
    whether its turn has a fact in hand, and "had", the ids of those that are not read again; a message with "unheard" where its
    host left out what it answers."""
    try:
        return {**_answer(server, asked, pool, rows), "waited": asked.get("waited", 0.0)}
    except _GivenUp:
        return {"busy": True}


def _answer(server: dict, asked: dict, pool: list, rows: list) -> dict:
    state, rule, act = server["STATE"], server["STATE"]["picker"].rule, "held" in asked
    every = [f for f in server["read_facts"]() if f["trust_score"] >= float(asked.get("min_trust", 0.3))]
    by_id, rows = {f["fact_id"]: f for f in every}, [{k: v for k, v in row.items() if k != "strict"} for row in rows]
    ids = [i for i in dict.fromkeys(fact["fact_id"] for fact in [*pool, *rows]) if i in by_id]
    bars = (rule.acts if asked["held"] else rule.act, rule.acts) if act else (
        asked.get("unheard") and rule.unheard or len(every) > WIDE and rule.wide or (rule.first, rule.later))
    out = {"facts": rows, "chosen": [], "bars": bars, **({} if act else {"pool": ids})}
    if not ids:
        return out
    text, before = str(asked.get("message") or asked["query"]), str(asked.get("before") or "")
    whole = f"{before}\n{text}" if before else text

    def read(query: str, some: list):
        """What the 4B reads of *some* behind *query*; None where the card had no room for it."""
        if time.monotonic() > asked.get("ends", math.inf):
            raise _GivenUp
        return _fitting(server, lambda: _checked(server["_judge_whole"]([server["_pair"](query, fact) for fact in some]), len(some)))

    with server["LOCK"]:
        more = _closest(server, [whole], every, NEAREST) if act else (
            _closest(server, _views(text, before), every, WIDE) if len(every) > WIDE else [])
        facts = [by_id[i] for i in dict.fromkeys([*ids, *more])]
        once = state.get("one_pass")  # where it does not work, forty pairs take longer than anyone waits
        look, most = not act and once and look_at(rule, len(every)), STEP if act else read_whole(rule, len(every))
        asks = [_ends(text, before)] if look else list(dict.fromkeys([text, whole]))
        fit = _fitting(server, lambda: _checked(_fits(state["picker"], asks, [_doc(f) for f in facts]), len(facts)))
        if fit is None:
            raise _GivenUp
        order, had = sorted(range(len(facts)), key=lambda i: -fit[i]), set(asked.get("had") or ())
        query = f"{asked['reply']}\n{whole}" if asked.get("reply") else whole
        with once.together(state["judge"][1]) if once else contextlib.nullcontext():
            if look:
                first, rest = order[:rule.kept], order[rule.kept:look]  # those are read whole in any case, and not looked at
                docs = [_short(facts[i]) for i in rest]
                docs = docs[:_room(server, rule, query, docs)] if len(rest) > most - len(first) else []
                seen = read(query, docs) if docs else None
                order = [*first, *(i for _, i in sorted(zip(seen, rest), key=lambda pair: -pair[0]))] if seen else order
            query = _named(query, [_title(facts[i]) for i in order[:NAMED]]) if rule.names else query
            order = [i for i in order if facts[i]["fact_id"] not in had][:most]
            strict = read(query, [facts[i] for i in order]) if order else []
    if strict is None:
        raise _GivenUp
    out["chosen"] = [{"fact_id": facts[i]["fact_id"], "strict": s} for i, s in zip(order, strict) if s > -math.inf]
    if strict and not out["chosen"]:
        raise ValueError("No reading is a number")
    return out if act else {**out, "still": max(strict) < rule.still, **({} if rule.hop == math.inf else {"hop": rule.hop})}
