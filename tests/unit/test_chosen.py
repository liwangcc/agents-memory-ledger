"""A small model picks and the 4B decides (engine/semantic/chosen.py), without a model."""
import contextlib
import hashlib
import io
import json
import math
import random
import os
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agents_memory_ledger import config, doctor, sidecar
from agents_memory_ledger.engine.semantic import acting, chosen, judged_recall, named, pieces, said_before
from agents_memory_ledger.service import Service
from test_instinct import configured, module
from test_said_before import KNOWN, REPLY, judged  # noqa: F401  the fixture
from test_sidecar_judge import server  # noqa: F401  the fixture

ADAPTER = next(iter(chosen.ADAPTERS))
JUDGE = {"judge_profile": chosen.PROFILE, "judge_adapter_sha256": ADAPTER}
RULE = chosen.Rule(first=1.0, later=2.5, act=.5, acts=1.5, looked=0)


def test_the_best_reading_has_a_bar_of_its_own_and_three_are_given_at_most():
    give = lambda *read: chosen.give([{"fact_id": n, "strict": s} for n, s in enumerate(read)], 1.0, 2.5)
    assert give() == give(1.0, -3.0) == []  # over the bar, not at it
    assert give(-1.0, 1.1, 1.05) == [1]  # the next ones need more
    assert give(2.5, 2.6, 9.0) == [2, 1]
    assert give(3.0, 4.0, 5.0, 6.0) == [3, 2, 1]
    assert give(4.0, 4.0) == [0, 1]  # as hs had them


def test_every_table_knows_each_adapter_that_has_a_rule():
    """A message of a judge that one of them lacks is looked up without that part of the pool, or its facts are held back for a name."""
    for adapter in chosen.ADAPTERS:
        judge = chosen.PROFILE, adapter
        assert all(judge in table for table in (pieces.CUT, named.CUT, said_before.CUT, judged_recall.OVER_NAMES, acting.BAR))
        assert f'PACKED = "{adapter}"' in Path(chosen.__file__).with_name("instinct.py").read_text("utf-8")  # it needs torch


def test_the_rule_in_use_looks_for_nothing_behind_what_it_gives():
    rule, = chosen.RULES.values()
    assert rule == (.5, 2.0, 1.25, 2.0, float("inf"), False, 8, -3.0, 40, 80.0, 2, 3200, (1.0, 2.0), (2.0, 2.25))


def gives(*ids, **more):
    """What the sidecar answers where the 4B has read those, each well over its bar."""
    return {"chosen": [{"fact_id": i, "strict": 9.0 - n} for n, i in enumerate(ids)], "bars": [1.0, 2.5], **more}


def reader():
    """one_pass.py in the sidecar's state. reader().held: whether the pairs read now have one question; reader().shared: of each that was."""
    def together(model):
        one.held = True
        yield
        one.held = False

    one = SimpleNamespace(together=contextlib.contextmanager(together), held=False)
    return one


def judge(server, monkeypatch, body, fit=lambda texts, doc: 0.0, read=lambda text: 0.0, rule=RULE,  # noqa: F811
          count=30, vector=lambda text: 1.0, one_pass=()):
    """/judge on a store of *count* where fact n is the n-th closest to any text, or the n-th farthest from one whose *vector* is
    -1: its answer, and what hs and the 4B were given. A character is a token."""
    facts = [{"fact_id": n, "content": f"Synthetic fact {n}.", "tags": f"keywords: Title {n}, word", "trust_score": .5 if n != 4 else .1} for n in range(1, count + 1)]
    picked, given, out, data = [], [], {}, json.dumps({"min_trust": .3, **body}).encode()
    monkeypatch.setattr(server.chosen, "START", 3.4)  # before the number: what a short look reads is none of what is read whole
    monkeypatch.setattr(server, "read_facts", lambda ids=None: [f for f in facts if ids is None or f["fact_id"] in ids])
    monkeypatch.setattr(server, "current_vector", lambda f: np.array([1.0 - f["fact_id"] / 100], dtype=np.float32))
    monkeypatch.setattr(server, "_judge_whole", lambda texts, alike=None: given.extend(texts) or [read(t) for t in texts])
    monkeypatch.setattr(server.chosen, "_fits", lambda hs, texts, docs: picked.append((texts, docs)) or [fit(texts, d) for d in docs])
    server.STATE.update(model=SimpleNamespace(encode=lambda texts, **_k: np.array([[vector(t)] for t in texts], dtype=np.float32)), device="cuda", ready=True,
                        judge=(lambda texts, **_k: {"input_ids": texts}, None, 0, 0, "cuda"), judge_adapter_sha256=ADAPTER,
                        picker=SimpleNamespace(rule=rule), one_pass=reader() if one_pass == () else one_pass)
    server.Handler.do_POST(SimpleNamespace(headers={"Content-Length": str(len(data))}, rfile=io.BytesIO(data), path="/judge",
                                           _send=lambda status, answer: out.update(answer, status=status)))
    if "bars" in out:
        out["give"] = chosen.give(out["chosen"], *out["bars"])
    return out, picked, given


def test_hs_orders_the_pool_and_the_4b_reads_only_what_it_picked(server, monkeypatch):  # noqa: F811
    """Of the pool, with the facts given by id and those behind the reply; the 4B reads the whole message, behind the reply."""
    body = {"query": "cut", "message": "the whole message", "ids": [25, 20], "k": 15, "before": "the reply", "nearer": -1.0, "behind": 5, "choose": True}
    fits = {"Title 20": 5.0, "Title 7\n": 4.0, "Title 15\n": 4.0, "Title 25": 3.0}
    out, picked, given = judge(server, monkeypatch, body, lambda _, doc: next((v for k, v in fits.items() if k in doc), -1.0),
                               lambda text: 1.5 if "fact 7." in text else 2.0 if "fact 15." in text else -4.0, RULE._replace(picked=3))
    (texts, docs), = picked
    assert texts == ["the whole message", "the reply\nthe whole message"]
    assert docs[:2] == ["Title 25\nSynthetic fact 25.", "Title 20\nSynthetic fact 20."] and len(docs) == 17  # 15 closest trusted ones
    assert not any("fact 4." in doc for doc in docs)
    assert [r["fact_id"] for r in out["chosen"]] == [20, 7, 15] and len(given) == 3  # ties as the pool has them
    assert all("the reply\nthe whole message" in text and "strict" not in text for text in given)
    assert out["give"] == [15] and out["status"] == 200  # 1.5 is enough for the best, not for the next
    assert {r["fact_id"] for r in out["facts"]} >= {25, 20} and not any("strict" in r for r in out["facts"])
    assert len(out["pool"]) == 17 and "hop" not in out
    assert len(judge(server, monkeypatch, body)[2]) == 8 and judge(server, monkeypatch, body, rule=RULE._replace(hop=1.5))[0]["hop"] == 1.5


def test_a_store_of_more_than_sixty_facts_adds_the_sixty_closest_to_any_part_of_the_message(server, monkeypatch):  # noqa: F811
    message = "a" * 400 + "b" * 400 + "c" * 100
    body = {"query": "cut", "message": message, "ids": [90], "k": 15, "before": "the reply", "nearer": -1.0, "behind": 5, "choose": True}
    out, ((_, docs),), given = judge(server, monkeypatch, body, lambda _, doc: float("fact 61." in doc), count=100)
    assert len(docs) == 61 and "Title 61\nSynthetic fact 61." in docs and len(given) == 8 and "fact 61." in given[0]
    assert sorted(out["pool"]) == [1, 2, 3, *range(5, 17), 90]  # what an act is looked up in: without them
    assert len(judge(server, monkeypatch, body, count=61)[1][0][1]) == 15  # 60 of them trusted
    assert chosen._views(message, "r" * 500) == ["a" * 400, "b" * 400, "c" * 100, "r" * 400 + " " + "a" * 400 + "b" * 100]
    assert chosen._views("short", "") == ["short"] and len(chosen._views("".join(map(str, range(2000))), "")) == 9


MESSAGE = {"query": "cut", "message": "the whole message", "ids": [], "k": 15, "before": "the reply", "nearer": -1.0, "behind": 5, "choose": True}
LOOK = RULE._replace(looked=60, tokens=math.inf, tau=1.0, kept=0)
number = lambda text: int(text.split("Title ")[1].split(",")[0].split("\n")[0])  # noqa: E731
short = lambda text: "fact" not in text.split("<Document>: ")[1]  # noqa: E731


def test_in_a_larger_store_the_4b_looks_at_sixty_and_picks_what_it_reads_whole(server, monkeypatch):  # noqa: F811
    """hs has the farthest first: the 60 farthest of 79 are looked at, and the 4B likes those numbered by twelve."""
    fit = lambda texts, doc: float(number(doc))  # noqa: E731
    read = lambda text: (float(number(text) % 12 == 0) if short(text) else .5 + number(text) / 50)  # noqa: E731
    monkeypatch.setattr(chosen, "WIDE", 60), monkeypatch.setattr(server.chosen, "WIDE", 60)
    far = lambda text: -1.0  # noqa: E731
    out, ((texts, _),), given = judge(server, monkeypatch, MESSAGE, fit, read, LOOK, count=100, vector=far)
    assert texts == ["the reply\nthe whole message"]  # hs reads each once before such a look
    looked, whole = [t for t in given if short(t)], [t for t in given if not short(t)]
    assert given == looked + whole and [number(t) for t in looked] == list(range(100, 40, -1))
    assert [r["fact_id"] for r in out["chosen"]] == [number(t) for t in whole] == [96, 84, 72, 60, 48, 100, 99, 98]  # then as hs had them
    assert all("<Query>: the reply\nthe whole message\n<Document>: " in t for t in given)  # the same question, with no names
    assert out["give"] == [100] and [r["strict"] for r in out["chosen"]][:2] == [.5 + 96 / 50, .5 + 84 / 50]  # by what it read whole
    named = judge(server, monkeypatch, MESSAGE, fit, read, LOOK._replace(names=True), count=100, vector=far)[2]
    assert named[:60] == looked and all({*t.split("<Candidates>: ")[1].split("\n")[0].split("; ")} == {
        f"Title {n}" for n in (96, 84, 72, 60, 48, 100, 99, 98)} for t in named[60:])  # of those it picked
    few = judge(server, monkeypatch, MESSAGE, fit, read, LOOK._replace(looked=20, picked=3), count=100, vector=far)[2]
    assert list(map(number, few)) == [*range(100, 80, -1), 96, 84, 100]


def test_a_long_message_leaves_room_for_a_look_at_fewer(server, monkeypatch):  # noqa: F811
    """The question and what is looked at are so many tokens at the most; the first of the order that fit, and fewer than sixteen are none."""
    fit = lambda texts, doc: float(number(doc))  # noqa: E731
    own = len(server.judge_doc("Synthetic ", "keywords: Title 99, word") + server._JUDGE_TAIL)  # of all but the 100th, which has a letter more
    question = len("the reply\nthe whole message")

    def looked(facts, rule=LOOK):
        rule = rule._replace(tokens=question + 1 + facts * own)
        out, ((texts, _),), given = judge(server, monkeypatch, MESSAGE, fit, lambda text: -float(number(text)), rule, count=100, vector=lambda text: -1.0)
        seen = [number(t) for t in given if short(t)]
        assert texts == ["the reply\nthe whole message"] and len(given) == len(seen) + 8 and seen == [*range(100, 100 - len(seen), -1)]
        assert [r["fact_id"] for r in out["chosen"]] == (seen[:-9:-1] if seen else [*range(100, 92, -1)])  # as hs has them, without a look
        return len(seen)

    assert [looked(n) for n in (70, 60, 59, 20, 16, 15, 0, -3)] == [60, 60, 59, 20, 16, 0, 0, 0]
    assert looked(20.9) == 20 and looked(50, LOOK._replace(looked=18)) == 18
    assert looked(50, LOOK._replace(looked=15)) == 15 and looked(14, LOOK._replace(looked=15)) == 0  # fewer are wanted, and have to fit


def test_how_many_are_read_grows_with_the_store():
    """The short look by 1 - exp(-facts / tau), and not in a store of 60 or less; and fewer whole in one of less than 20."""
    rule = RULE._replace(looked=40, tau=80.0)
    assert [chosen.look_at(rule, n) for n in (0, 60, 61, 66, 88, 132, 176, 264, 480, 10**6)] == [0, 0, 21, 22, 27, 32, 36, 39, 40, 40]
    assert chosen.look_at(rule._replace(tau=1e6), 61) == 8 and chosen.look_at(rule._replace(looked=0), 999) == 0
    assert [chosen.read_whole(rule, n) for n in (1, 3, 4, 11, 19, 20, 60, 999)] == [3, 3, 4, 5, 7, 8, 8, 8]
    assert chosen.read_whole(rule._replace(picked=3), 19) == 3 == chosen.read_whole(rule._replace(picked=3), 99)


def test_a_small_store_is_read_whole_in_part(server, monkeypatch):  # noqa: F811
    act = {"query": "the act", "k": 0, "nearer": -2.0, "closest_alone": True, **chosen.step(JUDGE, "the reply", "the message", (), False, set())}
    assert [len(judge(server, monkeypatch, MESSAGE, count=n)[2]) for n in (3, 9, 13, 20, 21)] == [3, 5, 6, 7, 8]  # the fourth is not trusted
    assert len(judge(server, monkeypatch, act, count=9)[2]) == 5


def test_the_first_of_hs_are_read_whole_whatever_the_look_says(server, monkeypatch):  # noqa: F811
    """Of any order and any readings; those two are not looked at, for it would change nothing."""
    monkeypatch.setattr(server.chosen, "WIDE", 60), monkeypatch.setattr(chosen, "WIDE", 60)
    r = random.Random(4)
    for _ in range(12):
        hs, look = {n: r.random() for n in range(1, 101)}, {n: r.random() for n in range(1, 101)}
        rule = LOOK._replace(kept=r.choice([0, 1, 2, 3]), looked=r.choice([12, 20, 40]))
        _, _, given = judge(server, monkeypatch, MESSAGE, lambda texts, doc: hs[number(doc)], lambda text: look[number(text)], rule, count=100)
        pool = [n for n in range(1, 62) if n != 4]  # the 60 closest that are trusted
        order = sorted(pool, key=lambda n: -hs[n])
        o, v = order[:rule.looked], [look[n] for n in order[:rule.looked]]
        eight = list(dict.fromkeys(o[:rule.kept] + [f for _, f in sorted(zip(v, o), key=lambda x: -x[0])]))[:8]
        assert [number(t) for t in given if not short(t)] == eight and [number(t) for t in given if short(t)] == o[rule.kept:]
    assert len(judge(server, monkeypatch, MESSAGE, rule=LOOK._replace(looked=8, kept=2), count=100)[2]) == 8  # all would be read whole: no look


def test_hs_reads_the_two_ends_of_a_long_message_before_a_look(server, monkeypatch):  # noqa: F811
    long, reply = "".join(map(str, range(400))), "".join(map(str, range(900, 0, -1)))
    assert chosen._ends(long, reply) == f"{reply[-300:]}\n{long[:400]}\n{long[-200:]}" and len(chosen._ends(long, reply)) == 902
    assert chosen._ends(long[:600], "") == long[:600] and chosen._ends(long[:601], "") == f"{long[:400]}\n{long[401:601]}"
    assert chosen._ends("short", "the reply") == "the reply\nshort"
    body = {**MESSAGE, "message": long, "before": reply}
    for rule, count, asks in ((LOOK, 100, [chosen._ends(long, reply)]), (LOOK, 60, [long, f"{reply}\n{long}"]), (RULE, 100, [long, f"{reply}\n{long}"])):
        _, ((texts, _),), given = judge(server, monkeypatch, body, rule=rule, count=count)
        assert texts == asks and all(f"<Query>: {reply}\n{long}\n<Document>: " in text for text in given)  # the 4B reads all of it


def test_when_the_4b_has_no_short_look(server, monkeypatch):  # noqa: F811
    asked = lambda body=MESSAGE, rule=LOOK, count=100, **more: len(judge(server, monkeypatch, body, rule=rule, count=count, **more)[2])  # noqa: E731
    act = {"query": "the act", "k": 0, "nearer": -2.0, "closest_alone": True, **chosen.step(JUDGE, "the reply", "the message", (70,), False, {1, 2})}
    assert asked() == 68 and asked(count=62) == 68 and asked(count=61) == 8  # 61 and 60 of them trusted
    assert asked(rule=RULE) == 8 and asked(act) == 5 and asked(one_pass=None) == 8
    one, held = reader(), []
    read = lambda text: held.append(one.held) or 0.0  # noqa: E731
    for rule, body in ((LOOK, MESSAGE), (RULE, MESSAGE), (LOOK, act)):  # all that is read for a request has one question
        judge(server, monkeypatch, body, rule=rule, count=100, one_pass=one, read=read)
    assert held == [True] * 81 and not one.held
    out = judge(server, monkeypatch, MESSAGE, rule=LOOK, count=100, read=lambda text: float("nan") if short(text) else number(text))[0]
    assert [r["fact_id"] for r in out["chosen"]] == [1, 2, 3, 5, 6, 7, 8, 9]  # a look that says nothing leaves them as hs had them


WAY = [("The ferry", "The harbour ferry leaves at seven from the east pier, but for Sundays.", ["east pier", "the ferry", "harbour"]),
       ("渡轮", "东码头的渡轮每天早上七点开，周日停一班；要带自行车的话得提前一天打电话说好，不然当天不一定有位子，冬天也一样。", ["东码头", "渡轮时间"]),
       ("Long", "The harbour ferry leaves at seven from the east pier, but for Sundays. " * 4, ["pier"]), ("Mixed", "发布 v2.3 之前先跑 make check，" * 6, ["make"]),
       ("Short", "It fits.", []), ("Two lines", "The first line.\nAnd the second one, which goes on for a while after that.", ["x"])]


def test_the_short_look_reads_the_very_text_it_was_counted_with(server, monkeypatch):  # noqa: F811
    """Of the text as much as 45 Chinese characters are wide, and the keywords, the title among them."""
    def cut(t):
        room = 45.
        for n, c in enumerate(t):
            room -= 1 if ord(c) > 0x2E7F else 1 / 3
            if room < 0:
                return t[:n]
        return t

    def way(query, v):
        whole = lambda q, v: server.pair_prefix(server._JUDGE_HEAD, server._JUDGE_READINGS["strict"], q) + server.judge_doc(  # noqa: E731
            v[1], "keywords: " + ", ".join([v[0], *(w for w in v[2] if w.casefold() != v[0].casefold())])) + server._JUDGE_TAIL
        return whole(query, [v[0], cut(v[1]), v[2]])

    stored = lambda v: "keywords: " + ", ".join([v[0], *(w for w in v[2] if w.casefold() != v[0].casefold())])  # noqa: E731
    facts = [{"fact_id": n, "content": v[1], "tags": stored(v), "trust_score": .5} for n, v in enumerate(WAY * 16, 1)]
    read = []
    server.STATE.update(picker=SimpleNamespace(rule=LOOK), one_pass=reader(), device="cuda", judge=(lambda texts, **_k: {"input_ids": texts}, None, 0, 0, "cuda"),
                        model=SimpleNamespace(encode=lambda texts, **_k: np.ones((len(texts), 1), dtype=np.float32)))
    monkeypatch.setattr(server, "read_facts", lambda ids=None: facts)
    monkeypatch.setattr(server, "current_vector", lambda f: np.ones(1, dtype=np.float32))
    monkeypatch.setattr(server.chosen, "_fits", lambda hs, texts, docs: [-float(n) for n in range(len(docs))])
    monkeypatch.setattr(server, "_judge_whole", lambda texts, alike=None: read.append(texts) or [0.0] * len(texts))
    server.chosen.answer(vars(server), {"query": "cut", "message": "第二个吧", "before": "两处都有。"}, facts[:60], [])
    assert read[0] == [way("两处都有。\n第二个吧", v) for v in (WAY * 16)[:60]] and len(read[1]) == 8
    untitled = server.chosen._short({"content": "x" * 50, "tags": "keywords: "})
    assert untitled == {"content": "x" * 50, "tags": "keywords: "}


def order(server, body, found, clock=None):  # noqa: F811
    """What /candidates answers to *body* where the closest are *found*."""
    out, data = {}, json.dumps({"query": "the ferry", "tau": -1, "limit": 99, "min_trust": .3, **body}).encode()
    server.Handler.do_POST(SimpleNamespace(headers={"Content-Length": str(len(data))}, rfile=io.BytesIO(data), path="/candidates",
                                           _send=lambda status, answer: out.update(answer, status=status)))
    assert out["status"] == 200, out
    return [c["fact_id"] for c in out["candidates"]]


def test_the_names_behind_a_search_come_in_the_order_of_hs(server, monkeypatch):  # noqa: F811
    """As much of the store as it reads in the time it has, a chunk at a time, and the rest as close as it is."""
    facts = [{"fact_id": n, "content": f"Synthetic fact {n}.", "tags": "keywords: Title", "trust_score": .5} for n in range(1, 11)]
    found, asked, now = [{"fact_id": n, "cos": 1 - n / 20} for n in range(1, 12)], [], [0.0]  # the 11th was deleted a moment ago
    monkeypatch.setattr(server, "sync_and_candidates", lambda *a: (found, 0, 11))
    monkeypatch.setattr(server, "read_facts", lambda ids=None: facts)
    monkeypatch.setattr(server.chosen, "CHUNK", 4)
    monkeypatch.setattr(server.chosen, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=lambda s: None))

    def fits(hs, texts, docs):
        asked.append((texts, len(docs)))
        now[0] += 1
        return [float(doc.split("fact ")[1][:-1]) % 7 for doc in docs]

    monkeypatch.setattr(server.chosen, "_fits", fits)
    server.STATE.update(ready=True, picker=SimpleNamespace(rule=RULE))
    fit = {"message": "the whole question", "fit": 9}
    assert order(server, fit, found) == [6, 5, 4, 3, 10, 2, 9, 1, 8, 7]
    assert asked == [(["the whole question"], 4), (["the whole question"], 4), (["the whole question"], 2)]
    now[0] = 0.0
    assert order(server, {**fit, "fit": 1.5}, found) == [6, 5, 4, 3, 2, 1, 8, 7, 9, 10]  # the last two not read
    assert order(server, {}, found) == [*range(1, 12)]
    server.STATE["picker"] = None  # the 2B, in the place of the one the service last saw
    assert order(server, fit, found) == [*range(1, 12)]


def test_a_message_is_told_whether_nothing_came_near_it(server, monkeypatch):  # noqa: F811
    """By the best of the eight that it read."""
    body = {"query": "the ferry", "message": "the ferry", "ids": [25], "k": 15, "choose": True}
    farthest = lambda _, doc: float(doc.split("fact ")[1][:-1])  # noqa: E731
    near = lambda strict, rule=RULE: judge(server, monkeypatch, body, farthest, lambda text: strict if "fact 25." in text else -9.0, rule)[0]  # noqa: E731
    assert near(-3.1)["still"] is True and near(-3.0)["still"] is near(1.5)["still"] is False
    assert near(-9.0, RULE._replace(still=-math.inf))["still"] is False and near(-1.0, RULE._replace(still=0.0))["still"] is True
    assert "still" not in judge(server, monkeypatch, {**body, "held": False, "had": [], "before": "x"}, read=lambda _: -9.0)[0]  # an act


def test_an_act_is_read_behind_its_message_and_that_behind_the_reply(server, monkeypatch):  # noqa: F811
    """In the 40 closest to it, the 15 closest to the message and it, and what was looked through for the message; what the session has is not read."""
    body = {"query": "the act", "k": 0, "nearer": -2.0, "closest_alone": True, **chosen.step(JUDGE, "the reply", "the message", (70, 999), False, {1, 2})}
    far = lambda text: -1.0 if text == "the message\nthe act" else 1.0  # noqa: E731
    out, ((texts, docs),), given = judge(server, monkeypatch, body, count=100, vector=far)
    assert texts == ["the act", "the message\nthe act"]
    assert {int(d.split("fact ")[1][:-1]) for d in docs} == {*range(1, 42), *range(86, 101), 70} - {4} and len(docs) == 56
    assert [r["fact_id"] for r in out["chosen"]] == [70, 3, 5, 6, 7] and all("the reply\nthe message\nthe act" in text for text in given)
    assert "pool" not in out and "hop" not in judge(server, monkeypatch, body, rule=RULE._replace(hop=1.5))[0]
    read = {3: 1.0, 4: 9.0, 5: 1.6}  # the 4th is not trusted, and so not read
    assert judge(server, monkeypatch, body, read=lambda text: next((v for k, v in read.items() if f"fact {k}." in text), .9))[0]["give"] == [5]
    for held, give in ((False, [3]), (True, [])):  # with nothing in hand the best one needs less
        assert judge(server, monkeypatch, {**body, "held": held}, read=lambda text: 1.4 if "fact 3." in text else 1.3)[0]["give"] == give
    without = judge(server, monkeypatch, {**body, "ids": []}, count=100, vector=far)[1][0][1]  # the service has started again
    assert len(without) == 55 and not any("fact 70." in doc for doc in without)
    everything = judge(server, monkeypatch, {**body, "had": list(range(1, 31))}, read=lambda _: 9.0)
    assert everything[0]["chosen"] == everything[0]["give"] == everything[2] == [] and everything[0]["status"] == 200


def test_the_4b_is_told_what_all_of_the_first_eight_are_called_where_its_rule_says_so(server, monkeypatch):  # noqa: F811
    message, act = {"query": "cut", "message": "the whole message", "ids": [], "k": 15, "before": "the reply", "nearer": -1.0, "behind": 5, "choose": True}, {
        "query": "the act", "ids": [], "k": 0, "before": "the message", "nearer": -2.0, "behind": 15, "closest_alone": True, "seen": [], "choose": True,
        "had": [16], "held": False}
    plain = judge(server, monkeypatch, message)[2]
    assert len(plain) == 8 and not any("Candidates" in text for text in plain)
    for body, count, end in ((message, 8, "the reply\nthe whole message"), (act, 5, "the message\nthe act")):
        fit = lambda texts, doc: float(doc.split("fact ")[1][:-1])  # the farthest first  # noqa: E731
        given = judge(server, monkeypatch, body, fit, rule=RULE._replace(names=True))[2]
        opening = os.path.commonprefix(given)
        assert len(given) == count and "\n<Document>: " in opening  # all of the line is in what one_pass.py reads once
        head, line = opening.split("\n<Document>: ")[0].rsplit("\n", 1)
        names = line.removeprefix("<Candidates>: ").split("; ")
        assert head.endswith(f"<Query>: {end}") and len(names) == 8 and set(names) == {f"Title {n}" for n in sorted(
            [n for n in range(1, 17) if n != 4], reverse=True)[:8]}
        assert names != sorted(names, key=lambda n: -int(n.split()[1]))  # no hint of the order
    assert sorted(chosen._named("q", ["b " * 40, "", "a\n c"]).split("\n<Candidates>: ")[1].split("; ")) == ["a c", ("b " * 40)[:60]]
    assert chosen._named("q", [""]) == "q" and chosen._named("q", ["x", "y"]) == chosen._named("q", ["y", "x"])


def test_what_fails_for_the_reply_leaves_the_message_and_a_bad_reading_its_fact_alone(server, monkeypatch):  # noqa: F811
    told = server.judge_message

    def failing(*a, **k):
        if len(a) > 9:
            raise RuntimeError("after the reply")
        return told(*a, **k)

    monkeypatch.setattr(server, "judge_message", failing)
    body = {"query": "cut", "ids": [], "k": 15, "before": "the reply", "nearer": -1.0, "behind": 5, "choose": True}
    out, picked, _ = judge(server, monkeypatch, body, read=lambda _: 3.0)
    assert out["status"] == 200 and len(out["give"]) == 3 and len(picked[0][1]) == 15
    bad = lambda *numbers: judge(server, monkeypatch, body, read=lambda text: {number(text): math.nan}.get(numbers[0] if number(text) in numbers else 0, 3.0))[0]  # noqa: E731
    assert [r["fact_id"] for r in bad(1)["chosen"]] == [2, 3, 5, 6, 7, 8, 9] and bad(1)["give"] == [2, 3, 5]
    assert judge(server, monkeypatch, body, read=lambda _: float("nan"))[0]["status"] == 500  # none of them is a number
    fits = judge(server, monkeypatch, body, lambda _, doc: float("nan") if "Title 1\n" in doc else 0.0, read=lambda _: 3.0)[0]
    assert [r["fact_id"] for r in fits["chosen"]] == [2, 3, 5, 6, 7, 8, 9, 10]  # the last that hs would take


def test_another_judge_answers_such_a_request_as_ever(server, monkeypatch):  # noqa: F811
    """A service that has not seen yet that its sidecar started again with the 2B."""
    told = judge(server, monkeypatch, {"query": "cut", "ids": [9], "k": 10, "choose": True})[0]
    assert "chosen" in told
    server.STATE["picker"] = None
    data, out = json.dumps({"query": "cut", "ids": [9], "k": 10, "choose": True, "before": "x", "behind": 1, "min_trust": .3}).encode(), {}
    server.Handler.do_POST(SimpleNamespace(headers={"Content-Length": str(len(data))}, rfile=io.BytesIO(data), path="/judge",
                                           _send=lambda status, answer: out.update(answer, status=status)))
    assert out["status"] == 200 and "chosen" not in out and any("strict" in r for r in out["facts"])


@pytest.fixture
def picks(judged, monkeypatch):  # noqa: F811
    """A service before the 4B. judged.more: what it answers beside the rows."""
    for key, value in JUDGE.items():
        monkeypatch.setitem(KNOWN, key, value)
    judged.asked_for = lambda: [body for route, body in judged.sent if route == "/judge"]
    return judged


def test_what_the_4b_gives_is_given_whatever_the_names(picks):
    umbrella, telescope, _ = picks.memory.ids
    picks.provider._retriever.names_fit = lambda text, f: False
    picks.facts = [{"fact_id": umbrella, "cos": .9, "rank": 0}]  # the closest of all, which it did not choose
    picks.more = {"chosen": [{"fact_id": telescope, "strict": 3.0}, {"fact_id": umbrella, "strict": .9}], "bars": [1.0, 2.5]}
    message = "Where did I leave it? " + "I was in the garden before that, and then in the hall. " * 20
    found = picks.ask(message)
    body, = picks.asked_for()
    assert found["fact_ids"] == [telescope] and not found["degraded"] and f"#{umbrella}=" not in found["context"]  # no pointers
    assert (body["choose"], body["k"], body["behind"], body["message"], body["before"]) == (True, 5, 15, message.strip(), " ".join(REPLY.split()))
    picks.ask(message, before="")
    assert picks.asked_for()[-1]["k"] == 15 and not {"before", "behind"} & picks.asked_for()[-1].keys()
    assert len(body["query"]) <= 500 and body["pieces"] and body["pairs"]  # the pool is the 2B's, and more


def test_what_was_given_is_not_given_again_and_nothing_takes_its_place(picks):
    umbrella, telescope, meeting = picks.memory.ids
    picks.more = gives(telescope)
    assert picks.ask("where does the second one stand")["fact_ids"] == [telescope]
    picks.more = gives(telescope, meeting)
    assert picks.ask("and the one after it, please")["fact_ids"] == [meeting]
    assert picks.provider._last_recall == 1 and umbrella not in picks.provider._injected


def test_what_those_given_lead_to_fills_the_places_left(picks, monkeypatch):
    """From one or two facts, over the bar that the sidecar names, behind the whole message and what it gave."""
    umbrella, telescope, meeting = picks.memory.ids
    far, sent, other = {}, [], picks.provider.transport

    def transport(route, body, timeout):
        if not (body or {}).get("scores_only"):
            return other(route, body, timeout)
        sent.append(body)
        return {"facts": [{"fact_id": i, "strict": far[i]} for i in body["ids"]]}

    def ask(message, give, **more):
        sent.clear()
        picks.more = gives(*give, **more)
        return picks.memory.recall(message, agent="t", session_id=message, source="person", before=REPLY)["fact_ids"]

    monkeypatch.setattr(picks.provider, "transport", transport)
    monkeypatch.setattr(judged_recall, "two_hop_candidates", lambda shown, _, max_cands: [i for i in picks.memory.ids if i not in shown][:max_cands])
    far.update({telescope: 1.6, meeting: 1.7})
    message = "where does the second one stand " + "and the others, which I have not seen for a while " * 12
    assert ask(message, [umbrella], hop=1.5) == [umbrella, meeting, telescope]  # the best first
    assert sent[0]["query"].startswith(f"{' '.join(REPLY.split())}\n{message.strip()}"[:800]) and sent[0]["ids"] == [telescope, meeting]
    assert ask("where is the one and the other", [telescope, umbrella], hop=1.5) == [telescope, umbrella, meeting]
    assert ask("where are they all kept now", [umbrella, telescope, meeting], hop=1.5) == [umbrella, telescope, meeting] and not sent
    assert ask("where is none of them kept", [], hop=1.5) == [] and not sent
    assert ask("where is that one kept, then", [umbrella]) == [umbrella] and not sent  # its rule has no bar for them
    far.update({telescope: 1.5, meeting: -3.0})
    assert ask("where is the first of them kept", [umbrella], hop=1.5) == [umbrella] and sent  # over the bar, not at it
    far.clear()  # a failure
    assert ask("where is the first of them now", [umbrella], hop=1.5) == [umbrella] and sent
    picks.provider._two_hop = False
    assert ask("where was the first of them kept", [umbrella], hop=1.5) == [umbrella] and not sent


def test_it_has_no_deeper_look_and_fails_as_any_other_judge(picks):
    picks.more = gives()
    assert picks.ask("where does the second one stand")["fact_ids"] == []
    ends = time.monotonic() + 5
    while picks.memory.deeper._thread and time.monotonic() < ends:
        time.sleep(.01)
    assert not picks.memory.deeper._thread and not any(route == "/deeper" for route, _ in picks.sent)
    picks.fails = TimeoutError()
    found = picks.ask("where does the second one stand now")
    assert found["degraded"] and found["degraded_reason"] == "timeout" and found["fact_ids"] == []


def test_an_act_is_looked_up_with_all_of_the_message_and_its_reply(picks):
    umbrella, telescope, meeting = picks.memory.ids
    picks.more = gives(umbrella, pool=[umbrella, meeting])
    message = "Add that table too. " + "It is for the reminders that people get when something is due. " * 12
    picks.provider._retriever.names_fit = lambda text, f: False
    picks.ask(message)
    picks.more = {"chosen": [{"fact_id": telescope, "strict": 1.0}, {"fact_id": meeting, "strict": 1.1}], "bars": [1.0, 2.5]}
    found = picks.memory.while_acting("write_file: db/0042.sql", agent="t", session_id="s", changes=True)
    body = picks.asked_for()[-1]
    assert found["fact_ids"] == [meeting]
    assert (body["choose"], body["behind"], body["query"], body["before"], body["reply"], body["held"]) == (
        True, 40, "write_file: db/0042.sql", message.strip(), " ".join(REPLY.split()), True)
    assert (body["had"], body["seen"], body["ids"], acting.MOST) == ([umbrella], [], [umbrella, meeting], 2)
    picks.memory.acting._held["t:s"][5] = None  # the pool is kept in this process alone
    picks.memory.while_acting("write_file: db/0043.sql", agent="t", session_id="s", changes=True)
    assert picks.asked_for()[-1]["ids"] == [] and picks.asked_for()[-1]["had"] == sorted([umbrella, meeting])


def test_an_act_is_told_whether_its_own_turn_has_a_fact_in_hand(picks):
    umbrella, telescope, _ = picks.memory.ids
    act = lambda name: picks.memory.while_acting(name, agent="t", session_id="s", changes=True) and picks.asked_for()[-1]["held"]  # noqa: E731
    picks.more = gives(umbrella)
    picks.ask("where does the second one stand")
    picks.more = gives()
    picks.ask("and where are the others, please")
    assert not act("write_file: one")  # what the turn before had is not in this one's hand
    picks.more = gives(telescope)
    assert not act("write_file: two") and act("write_file: three")


def test_no_act_is_looked_up_after_a_message_that_nothing_came_near(picks):
    """Of that turn alone, and only where the message was read."""
    acts = lambda: len([body for body in picks.asked_for() if "held" in body])  # noqa: E731
    act = lambda name: picks.memory.while_acting(name, agent="t", session_id="s", changes=True)  # noqa: E731
    quiet, near = gives(pool=picks.memory.ids, still=True), gives(still=False)
    picks.more = quiet
    picks.ask("add that table too, please")
    assert act("write_file: one")["fact_ids"] == [] and acts() == 0
    picks.more = near
    picks.ask("and the view on it, please")
    act("write_file: two")
    assert acts() == 1
    picks.more = gives()  # a sidecar that does not say
    picks.ask("and the index on it, please")
    act("write_file: three")
    assert acts() == 2
    picks.fails = TimeoutError()
    assert picks.ask("and the trigger on the reminder table, please")["degraded"]
    picks.fails, picks.provider._judge_paused, picks.provider._judge_slow = None, 0.0, 0.0
    act("write_file: four")
    assert acts() == 3
    picks.more = quiet  # the same message again, once the sidecar answers
    picks.ask("and the trigger on the reminder table, please", late=True)
    act("write_file: five")
    assert acts() == 3
    picks.ask("where are they all kept now", source="explicit", before="")  # the agent's own search is no message
    picks.more = near
    picks.ask("and the next one, please")
    act("write_file: six")
    assert acts() == 4


def test_the_service_waits_longer_for_the_4b_and_takes_it_for_slow_later(picks, monkeypatch):
    waits, other, now = [], picks.provider.transport, [100.0]

    def transport(route, body, timeout):
        waits.append((route, timeout))
        now[0] += took if route == "/judge" else 0
        return other(route, body, timeout)

    monkeypatch.setattr(picks.provider, "transport", transport)
    monkeypatch.setattr("agents_memory_ledger.engine.semantic.time", SimpleNamespace(monotonic=lambda: now[0]))
    ask = lambda message: (waits.clear(), picks.ask(message), [t for route, t in waits if route == "/judge"])[-1]  # noqa: E731
    picks.more, took = gives(), 4.2
    assert ask("where does the second one stand") == [5.0] and picks.provider._judge_slow == 0.0
    took = 4.3
    ask("where does the third one stand")
    assert picks.provider._judge_slow == now[0] - 4.3 + 12.0  # no reply and no act for a moment
    picks.provider._sem_timeout = 5.5
    assert ask("where does the fourth one stand") == [5.5]
    for key, value in dict(zip(KNOWN, next(iter(said_before.CUT)))).items():
        monkeypatch.setitem(KNOWN, key, value)
    picks.more, picks.provider._sem_timeout, picks.provider._judge_health_until, took = {}, .4, 0.0, .8
    assert ask("where does the fifth one stand") == [1.5] and picks.provider._judge_slow > now[0]  # the 2B, as ever
    assert sidecar.INSTINCT_4B_FLOOR_MS == 1000 * chosen.SECONDS <= config.RECALL_LIMIT_MS and sidecar.INSTINCT_4B == chosen.PROFILE


def test_the_names_behind_a_search_are_asked_for_by_hs(picks, monkeypatch):
    umbrella, telescope, meeting = picks.memory.ids
    sent, other = [], picks.provider.transport

    def transport(route, body, timeout):
        if route == "/candidates":
            sent.append((body, timeout))
            return {"candidates": [{"fact_id": i, "cos": .5} for i in (meeting, umbrella, telescope)]}
        return other(route, body, timeout)

    monkeypatch.setattr(picks.provider, "transport", transport)
    picks.provider._names, picks.more = 3000, gives(umbrella)
    search = lambda text: picks.ask(text, source="explicit", before="")  # noqa: E731
    found = search("where does the second one stand")
    (body, wait), = sent
    assert found["fact_ids"] == [umbrella] and [line.split("=")[0] for line in found["block"].splitlines() if line.startswith("#") and "=" in line] == [f"#{meeting}", f"#{telescope}"]
    assert (body["fit"], body["message"], wait) == (chosen.FIT, "where does the second one stand", chosen.FIT + 1.0)
    for key, value in dict(zip(KNOWN, next(iter(said_before.CUT)))).items():
        monkeypatch.setitem(KNOWN, key, value)
    picks.more, picks.provider._judge_health_until = {}, 0.0
    search("where does the third one stand")
    assert sent[1][0].keys() == {"query", "tau", "limit", "min_trust"} and sent[1][1] == min(picks.provider._sem_timeout, 1.0)  # as ever


def test_an_explicit_recall_leaves_what_an_act_is_looked_up_with(picks):
    picks.more = gives()
    picks.ask("add that table too, please")
    picks.ask("how are tables named", before="", source="explicit")
    assert picks.memory.acting.whole("t:s")[1] == "add that table too, please"


def test_the_sidecar_is_given_hs_with_the_4b_and_the_settings_ask_for_it(tmp_path, monkeypatch):
    """And no adapter: the 4B has its own in its file."""
    profile = {"models.reranker.profile": chosen.PROFILE, "models.reranker.adapter": ""}
    for lacks in ({}, {"models.reranker.wide_hs": "hs", "models.reranker.model": ""}):
        with pytest.raises(config.ConfigError, match="Instinct 4B requires"):
            configured(tmp_path, **profile, **lacks)
    settings = configured(tmp_path, **profile, **{"models.reranker.wide_hs": "hs"})
    monkeypatch.setattr(sidecar, "health", lambda *a, **kw: None)
    monkeypatch.setattr(sidecar.subprocess, "Popen", lambda *a, **kw: SimpleNamespace(pid=1, env=kw["env"]))
    env = sidecar.start(settings).env
    assert env["SEMANTIC_JUDGE_PROFILE"] == chosen.PROFILE and env["SEMANTIC_WIDE_HS"] == str(tmp_path / "hs")
    assert env["SEMANTIC_JUDGE_MODEL"] == str(tmp_path / "large") and "SEMANTIC_JUDGE_ADAPTER" not in env


def ready(tmp_path, monkeypatch, **more):
    """A service's settings with the 4B, whose sidecar answers; the doctor's findings, and what it timed."""
    settings = configured(tmp_path, **{"models.reranker.profile": chosen.PROFILE, "models.reranker.adapter": "", "models.reranker.wide_hs": "hs",
                                       "recall.explicit_wide": True, **more})
    for folder in (tmp_path / "hs", tmp_path / "large", settings.file(settings.values["models"]["embedding"]["model"])):
        folder.mkdir(parents=True)
    (tmp_path / "hs/config.json").write_bytes(b"the one that was taught")
    monkeypatch.setitem(chosen.TAUGHT, "config.json", hashlib.sha256(b"the one that was taught").hexdigest())
    timed = []
    monkeypatch.setattr(sidecar, "state", lambda config: {"state": "ready", "judge_loaded": True, "store_id": "s", "device": "cuda", "wide_prefilter": None,
                                                          "judge_profile": settings.values["models"]["reranker"]["profile"]})
    monkeypatch.setattr(sidecar, "lacking", lambda *a, **k: 0)
    monkeypatch.setattr(sidecar, "timed", lambda url, store, route, body, *a: timed.append((route, body)) or ((took if route == "/judge" else 30.0), ""))
    monkeypatch.setattr(doctor.time, "sleep", lambda s: None)
    monkeypatch.setattr(doctor.client, "find", lambda *a: None)
    with contextlib.closing(sqlite3.connect(settings.file(settings.values["storage"]["database"]))) as store:
        store.execute("CREATE TABLE IF NOT EXISTS facts (fact_id INTEGER)")
        store.execute("INSERT INTO facts VALUES (1)")
        store.commit()

    def found(ms):
        nonlocal took
        took, notes = ms, []
        timed.clear()
        doctor._models(settings, lambda check, level, message, fix="", **more: notes.append((check, level, message, more)))
        return [n for n in notes if n[1] != "info" or n[0] == "models.speed"]

    took = 0.0
    return settings, found, timed


def test_the_doctor_times_the_4b_as_a_message_has_it_and_by_its_own_wait(tmp_path, monkeypatch):
    settings, found, timed = ready(tmp_path, monkeypatch)
    _, (_, level, said, more) = found(3200)  # over the 1.5 s of the 2B; one fact is no fifth of a turn here
    assert level == "info" and "Instinct 4B takes 3200 ms for a message" in said and more["measured"]["judge_wait_ms"] == 5000
    assert more["measured"]["judge_turn_ms"] == 3200 and timed[-1][1]["choose"] is True and timed[-1][1]["k"] == 15 and timed[-1][1]["message"]
    _, (_, level, said, more) = found(5300)  # half as much again is more than a host allows
    assert level == "warning" and more["set"] == {"models.reranker.enabled": False} and "Instinct 2B is quicker" in said
    (tmp_path / "hs/config.json").write_bytes(b"the public one")
    (check, level, said, _), *_ = found(900)
    assert (check, level) == ("models.reranker.wide_hs", "error") and "the public one is not" in said
    (tmp_path / "hs/config.json").unlink()
    (tmp_path / "hs").rmdir()
    (check, level, said, _), *_ = found(900)
    assert (check, level) == ("models.reranker.wide_hs", "error") and "Instinct 4B does not load without it" in said


def test_the_doctor_times_the_2b_as_ever(tmp_path, monkeypatch):
    _, found, timed = ready(tmp_path, monkeypatch, **{"models.reranker.profile": "instinct-2b-int8", "models.reranker.adapter": "lora"})
    (tmp_path / "lora").touch()
    (check, _, _, _), _, (_, level, said, more) = found(200)
    assert check == "models.reranker.wide_hs" and timed[-1][1] == {"query": doctor._PROBE, "ids": [1], "k": 10}
    assert level == "info" and more["measured"]["judge_wait_ms"] == 1500 and more["measured"]["judge_turn_ms"] == 1000 and "the 1 fact the store holds" in said


@pytest.mark.parametrize("profile, held", [(chosen.PROFILE, 0.0), ("instinct-2b-int8", 2.4)])
def test_while_models_load_the_time_of_the_lookup_is_kept_back(tmp_path, monkeypatch, profile, held):
    """A host allows 7 seconds and its hook keeps 2 for the lookup, which the 4B may take 5 for."""
    settings = configured(tmp_path, **{"models.reranker.profile": profile, "models.reranker.wide_hs": "hs", "models.reranker.adapter": "lora"})
    now = [0.0]
    monkeypatch.setattr("agents_memory_ledger.service.time", SimpleNamespace(monotonic=lambda: now[0]))
    waiting = SimpleNamespace(config=settings, semantic={"state": "starting"}, stopping=SimpleNamespace(wait=lambda s: now.__setitem__(0, now[0] + s)))
    Service._await_judge(waiting, 2.4)
    assert now[0] == pytest.approx(held, abs=.11)
    Service._await_judge(waiting, 5.0)
    assert now[0] - held == pytest.approx(5.0 - (3.5 if not held else 0), abs=.25)


def test_the_names_are_in_the_opening_that_one_pass_reads_once(monkeypatch):
    torch = pytest.importorskip("torch")
    m, read = module("one_pass"), []
    monkeypatch.setattr(m, "_read", lambda model, openings, rows, *_: read.append((openings, rows)) or torch.zeros(len(rows), 1))
    query = chosen._named("the message", [f"Title {n}" for n in range(8)])
    texts = [f"<Instruct>: this\n<Query>: {query}\n<Document>: {n} is a fact" for n in range(8)]
    assert m.logits(SimpleNamespace(), [list(map(ord, text)) for text in texts]).shape == (8, 1)
    ((opening,), rows), = read
    assert "".join(map(chr, opening)) == texts[0].split("0 is a fact")[0] and "<Candidates>: Title" in texts[0]
    assert sorted("".join(map(chr, own)) for own, _ in rows) == [f"{n} is a fact" for n in range(8)]


def test_hs_counts_the_better_of_two_readings_in_the_order_asked():
    torch = pytest.importorskip("torch")
    hs = SimpleNamespace(device="cpu", tokenizer=lambda a, b, **_: _Batch(pair=torch.tensor([[float(t), float(d)] for t, d in zip(a, b)])),
                         model=lambda pair: SimpleNamespace(logits=pair[:, 1:] * (pair[:, :1] - 2)))
    assert chosen._fits(hs, ["1", "3"], ["5", "-70", "9"]) == [5.0, 70.0, 9.0]


class _Batch(dict):
    def to(self, _device):
        return self
