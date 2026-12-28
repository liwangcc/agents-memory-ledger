"""A fact whose name a message says, read with the part of the message that says it (engine/semantic/named.py), without a model."""
import json
from io import BytesIO
from pathlib import Path
import re
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from agents_memory_ledger.engine.semantic import named, pieces
from conftest import add as add_fact
from test_said_before import KNOWN, judged  # noqa: F401  the fixture
from test_sidecar_judge import server  # noqa: F401  the fixture

E2 = next(iter(named.CUT))[1]
# A stand-in for the judge's vocabulary: these are one piece each, every other character is a piece of its own.
WORDS = ("应该", "需要", "按照", "如果", "机器", "环境", "目录", "连接", "方式", "训练", "数据", "升级", "检查", "should", "need", "check", "the", "machine", "Windows",
         "windows", "is", "for", "restart", "guide")
PIECES = re.compile("|".join([*(rf" ?{w}(?![a-z])" if w.isascii() else w for w in sorted(WORDS, key=len, reverse=True)), r"[\s\S]"]))


def encode(text):
    return [m.span() for m in PIECES.finditer(text)]


def names(*parts):
    return named.Names(encode).of(parts)[0]


def row(fact_id, title, *keywords, text="Synthetic."):
    return {"fact_id": fact_id, "content": text, "tags": "keywords: " + ", ".join((title, *keywords)), "trust_score": .5}


def test_a_name_counts_and_a_word_anybody_uses_does_not():
    assert {"a6000", "3080"} <= names("a6000 和 3080 的连接方式")
    assert names("应该需要按照", "需要", "should", "need", "如果 升级") == frozenset()
    assert names("折页的环境目录") == {"折页"}  # two characters the vocabulary has no word for, up to one that joins
    assert names("restart the machine", "Check the guide") == frozenset()  # a capital that opens a text says nothing
    assert "windows" in names("the guide for Windows") and "windows" in names("从 Windows 升级")
    assert names("lab-a6000-48G") >= {"lab-a6000-48g", "a6000"}


def test_amounts_years_and_round_numbers_are_no_names():
    for text in ("等 30s", "10GB 数据", "2026 训练", "500 升级", "3080 元", "3080元"):
        assert not names(text) & {"30s", "10gb", "2026", "500", "3080"}, text


@pytest.mark.parametrize("message, said", [("去 a6000 上跑", {"a6000"}), ("登到 LAB-A6000-48G 上看看", {"a6000"}), ("3080 空着吗", {"3080"}), ("花了 3080 元", set()),
                                            ("a60001 和 13080", set()), ("应该按照需要升级", set())])
def test_a_name_is_heard_as_a_word_or_a_part_of_a_compound(message, said):
    facts = [row(1, "a6000 的连接方式"), row(2, "3080 的连接方式"), row(3, "应该按照需要升级训练", "需要")]
    hits = named.Index(encode).hits(facts, [message])
    assert {name for v in hits.values() for _, _, name in v} - {"应该按照需要升级训练"} == said


def test_who_stands_in_every_other_fact_points_to_none():
    facts = [row(i, "caroline 的训练") for i in range(named.NAME_DF + 1)] + [row(99, "a6000 的连接方式")]
    index = named.Index(encode)
    assert set(index.hits(facts, ["caroline 说 a6000 空着"])) == {99}
    assert set(index.hits(facts[1:], ["caroline 说 a6000 空着"])) == {99, *range(1, named.NAME_DF + 1)}


def test_a_name_found_in_one_fact_is_one_in_all():
    facts = [row(1, "灰扣的环境"), row(2, "灰扣重开的目录"), row(3, "需要升级")]  # by itself the second says 灰扣重开
    assert names("灰扣重开的目录") == {"灰扣重开"}
    assert set(named.Index(encode).hits(facts, ["退包已经拷到灰扣上了"])) == {1, 2}


def test_a_name_counts_for_many_facts_and_a_phrase_only_while_few_carry_it():
    many = [row(i, "a6000 的连接方式", "升级 数据 目录") for i in range(1, 10)]
    index = named.Index(encode)
    assert set(index.hits(many, ["a6000 空着吗"])) == set(range(1, 10))
    assert index.hits(many, ["升级 数据 目录"]) == {} and set(index.hits(many[:3], ["升级 数据 目录"])) == {1, 2, 3}
    assert set(index.hits(many, ["a6000 空着吗"], skip=range(2, 10))) == {1}


def test_the_index_follows_the_store_and_works_a_fact_out_once():
    asked = []
    index = named.Index(lambda text: asked.append(text) or encode(text))
    facts = [row(1, "a6000 的连接方式")]
    index.hits(facts, ["a6000"])
    before = len(asked)
    assert set(index.hits(facts, ["a6000"])) == {1} and len(asked) == before
    assert set(index.hits([*facts, row(2, "折页的目录")], ["折页在哪"])) == {2}
    assert not any("a6000" in text for text in asked[before:])
    assert index.hits([row(2, "折页的目录")], ["a6000"]) == {}  # forgotten with its fact


def test_an_index_that_followed_the_store_is_one_made_anew():
    steps = [[row(1, "灰扣重开的目录")], [row(1, "灰扣重开的目录"), row(2, "灰扣的环境", "a6000")], [row(2, "灰扣的环境"), row(3, "a6000 的目录")], [row(1, "灰扣重开的目录"), row(3, "a6000 的目录")]]
    kept = named.Index(encode)
    for facts in steps:
        kept.hits(facts, [])
        made = named.Index(encode)
        made.hits(facts, [])
        assert {w: sorted(v) for w, v in kept._facts.items()} == {w: sorted(v) for w, v in made._facts.items()}


def test_the_lookup_by_first_letters_finds_what_going_through_every_name_finds():
    facts = [row(1, "a6000 的连接方式", "lab-a6000-48G"), row(2, "折页的格眼环境"), row(3, "tinbox/trend.db 检查"), row(4, "从 Windows 升级", "升级 数据 目录")]
    index = named.Index(encode)
    for low in ("在折页上跑", "/mnt/tinbox/trend.db", "看 lab-a6000-48g", "格眼 a6000 windows", "升级 数据 目录 吧", "没有名字"):
        found = {name for v in index.hits(facts, [low]).values() for _, _, name in v}
        assert found == {w for w in index._facts if named.stands(w, low)}, low


def test_what_is_read_is_the_named_sentence_and_what_follows_it_in_whole_sentences():
    cut = ["开头一句。", "登到 a6000 上。", "跑一下。", "x" * 295, "尾巴。"]
    assert named.passage(cut, 1) == "登到 a6000 上。跑一下。"
    assert named.passage(cut, 3) == "x" * 295 + " 尾巴。" and named.passage(cut, 4) == "尾巴。"
    assert named.passage(["y" * 400, "z."], 0) == "y" * 400  # that sentence at the least


def test_the_name_that_fewest_facts_carry_goes_first_then_the_closest_sentence():
    hits = {1: [(9, 0, "a6000")], 2: [(1, 0, "折页"), (1, 1, "折页")], 3: [(1, 1, "3080")], 4: [(1, 0, "x9")]}
    cos = {(0, 1): .9, (0, 2): .2, (1, 2): .6, (1, 3): .1}  # the fourth has no vector
    pick = lambda **k: named.pick(hits, lambda at, fact: cos.get((at, fact)), **k)
    assert pick() == [(2, 1, "折页"), (3, 1, "3080"), (1, 0, "a6000")] and pick(most=2) == pick()[:2]


def ready(server, monkeypatch, facts, strict=5.0):  # noqa: F811
    given = []
    tok = SimpleNamespace(backend_tokenizer=SimpleNamespace(encode=lambda text, add_special_tokens: SimpleNamespace(offsets=encode(text))))
    monkeypatch.setattr(server, "read_facts", lambda: facts)
    monkeypatch.setattr(server, "current_vector", lambda f: np.array([1.0 - f["fact_id"] / 100], dtype=np.float32))
    monkeypatch.setattr(server, "_judge_whole", lambda texts, *_: given.extend(texts) or [strict] * len(texts))
    monkeypatch.setattr(server, "PROFILE", "instinct-2b-int8")
    server.STATE.update(ready=True, model=SimpleNamespace(encode=lambda texts, **_: np.ones((len(texts), 1), dtype=np.float32)), device="cuda",
                        judge=(tok, None, 0, 0, "cuda"), judge_adapter_sha256=E2)
    server.STATE["named"] = None
    server.named_index().hits(facts, ())  # as the background thread does, before the first message
    return given


def post(server, path, body):  # noqa: F811
    answers, raw = [], json.dumps(body).encode()
    server.Handler.do_POST(SimpleNamespace(path=path, headers={"Content-Length": str(len(raw))}, rfile=BytesIO(raw), _send=lambda code, out: answers.append((code, out))))
    return answers[0]


def judge(server, query, names, **more):  # noqa: F811
    code, out = post(server, "/judge", dict(query=query, ids=[], k=1, min_trust=.3, named=names, **more))
    return code, out.get("facts"), [(r["query"], r["fact_id"], r["strict"]) for r in out.get("named", ())]


TWO = dict(sentences=["先看折页。", "再去 a6000。"], texts=["先看折页。再去 a6000。", "再去 a6000。"], skip=[], k=2)


def test_one_pass_reads_the_message_and_each_named_fact_with_its_own_passage(server, monkeypatch):  # noqa: F811
    passes, given = [], ready(server, monkeypatch, [row(1, "a6000 的连接方式"), row(2, "折页的目录"), row(3, "训练 数据")])
    one = server._judge_whole
    monkeypatch.setattr(server, "_judge_whole", lambda texts, *more: passes.append(list(texts)) or one(texts, *more))
    monkeypatch.setitem(server.JUDGE_NEAREST, "cuda", 1)
    whole = "先看折页。再去 a6000。然后收工。"
    assert judge(server, whole, None)[0] == 200 and len(passes) == 1
    code, facts, said = judge(server, whole, TWO)
    assert code == 200 and said == [(0, 2, 5.0), (1, 1, 5.0)] and len(passes) == 2
    assert passes[1][:len(passes[0])] == passes[0]  # what was read before is read first, in the same words
    assert "先看折页。再去 a6000。" in passes[1][-2] and "先看折页" not in passes[1][-1] and facts == judge(server, whole, None)[1]
    assert judge(server, whole, {**TWO, "skip": [1, 2]})[2] == [] and len(given) == 5 * len(passes[0]) + 2 - len(passes[0])


def test_names_stand_beside_sentences_and_the_reply(server, monkeypatch):  # noqa: F811
    ready(server, monkeypatch, [row(1, "a6000 的连接方式"), row(2, "折页的目录"), row(3, "训练 数据")])
    more = dict(pieces=TWO["sentences"], pairs=3, before="the reply", nearer=-1.0, behind=2)
    body = dict(query="先看折页。再去 a6000。", ids=[], k=0, min_trust=.3, **more)
    (_, bare), (code, out) = post(server, "/judge", body), post(server, "/judge", {**body, "named": TWO})
    assert code == 200 and [r["fact_id"] for r in out["named"]] == [2]  # the second is read with its sentence among the pieces
    assert {**out, "ms": 0} == {**bare, "ms": 0, "named": out["named"]}


def test_a_fact_read_with_the_same_words_is_not_read_twice(server, monkeypatch):  # noqa: F811
    given = ready(server, monkeypatch, [row(1, "a6000 的连接方式"), row(2, "a6000 的目录")])
    monkeypatch.setitem(server.JUDGE_NEAREST, "cuda", 1)
    names = dict(sentences=["去 a6000"], texts=["去 a6000"], skip=[], k=4)
    code, _, said = judge(server, "去 a6000", names)
    assert code == 200 and len(given) == 2 and len(said) == 1  # the closest is read with the message, and the message is all there is


def test_a_fact_that_is_not_trusted_is_not_read_and_the_tokenizer_is_never_used_by_two(server, monkeypatch):  # noqa: F811
    facts = [{**row(1, "a6000 的连接方式"), "trust_score": .1}, row(2, "a6000 的目录")]
    ready(server, monkeypatch, facts)
    monkeypatch.setattr(server, "read_facts", lambda: [*facts, row(3, "折页的环境")])  # one the index does not know yet
    encode_one, held = server.STATE["judge"][0].backend_tokenizer.encode, []
    monkeypatch.setattr(server.STATE["judge"][0].backend_tokenizer, "encode", lambda *a, **k: held.append(server.LOCK._is_owned()) or encode_one(*a, **k))
    code, _, said = judge(server, "看看。去 a6000。", dict(sentences=["去 a6000。"], texts=["去 a6000。"], k=4))
    assert code == 200 and [fact for _, fact, _ in said] == [2] and held and all(held) and not server.LOCK._is_owned()


def test_no_more_is_embedded_where_the_sentences_are_already(server, monkeypatch):  # noqa: F811
    ready(server, monkeypatch, [row(1, "a6000 的连接方式"), row(2, "折页的目录")])
    asked, one = [], server._vectors
    monkeypatch.setattr(server, "_vectors", lambda texts: asked.append(list(texts)) or one(texts))
    judge(server, "先看折页。再去 a6000。", TWO, pieces=TWO["sentences"], pairs=2)
    assert len(asked) == 1
    judge(server, "应该按照需要升级。然后训练。", dict(sentences=["应该按照需要升级。"], texts=["应该按照需要升级。"], k=2))
    assert len(asked) == 2  # no name is said: only the message
    judge(server, "先看折页。再去 a6000。", TWO)
    assert asked[3] == sorted(TWO["sentences"])


def test_what_fails_for_a_name_leaves_the_rest(server, monkeypatch):  # noqa: F811
    ready(server, monkeypatch, [row(1, "a6000 的连接方式"), row(2, "折页的目录")])
    monkeypatch.setattr(server.named, "groups", lambda *_: 1 / 0)
    code, facts, said = judge(server, "先看折页。再去 a6000。", TWO, pieces=TWO["sentences"], pairs=2, before="the reply", nearer=-1.0, behind=1)
    assert code == 200 and facts and said == []


def test_only_a_judge_it_was_measured_with_answers(server, monkeypatch):  # noqa: F811
    ready(server, monkeypatch, [row(1, "a6000 的连接方式")])
    assert named.health(server.STATE, "instinct-2b-int8") == {"named": named.VERSION}
    monkeypatch.setitem(server.STATE, "judge_adapter_sha256", "other")
    assert named.health(server.STATE, "instinct-2b-int8") == {"named": 0}
    code, facts, said = judge(server, "先看折页。再去 a6000。", TWO)
    assert code == 200 and facts and said == []


def test_what_a_request_asks_out_of_bounds_or_out_of_form_is_left_out(server, monkeypatch):  # noqa: F811
    ready(server, monkeypatch, [row(1, "a6000 的连接方式")])
    many = ["a6000"] * 33
    for wrong in ({**TWO, "texts": ["one"]}, {**TWO, "k": 9}, {**TWO, "k": 0}, {**TWO, "k": "x"}, dict(sentences=many, texts=many, k=1), {}, [1], dict(sentences=[], texts=[], k=2), None):
        assert named.wanted(wrong) is None
        code, facts, said = judge(server, "去 a6000", wrong)
        assert code == 200 and facts and said == []


def test_a_message_does_not_wait_for_the_names_of_a_whole_store(server, monkeypatch):  # noqa: F811
    facts = [row(1, "a6000 的连接方式")]
    ready(server, monkeypatch, facts)
    index = server.named_index()
    assert index.hits(facts, ["a6000"], wait=False)
    with index._lock:
        assert index.hits(facts, ["a6000"], wait=False) == {}
        assert judge(server, "看看。去 a6000。", dict(sentences=["去 a6000。"], texts=["去 a6000。"], k=4))[::2] == (200, [])
    server.STATE["named"] = None
    assert server.named_index().hits(facts, ["a6000"], wait=False) == {} and server.named_index().hits(facts, ["a6000"])


def test_a_sentence_already_read_with_the_fact_leaves_its_place_to_another(server, monkeypatch):  # noqa: F811
    given = ready(server, monkeypatch, [row(i, "a6000 的目录", text=f"Synthetic {i}.") for i in range(1, 5)])
    last = dict(sentences=["去 a6000。"], texts=["去 a6000。"], k=2)
    code, _, said = judge(server, "先看看。去 a6000。", last, pieces=["去 a6000。"], pairs=2)
    assert code == 200 and [fact for _, fact, _ in said] == [3, 4] and len(given) == len(set(given))


@pytest.mark.parametrize("name", ["a6000", "3080", "lab-a6000", "caroline's pots", "折页", "c++"])
def test_a_name_stands_where_a_pattern_would_find_it(name):
    pattern = re.compile(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])")
    for low in ("", name, f"x{name}", f"{name}9", f"-{name}-", f"x{name} {name}", f"在{name}上", f"{name} 元", f"{name}元,{name}", f"{name}{name}"):
        found = name in low if named._HAN.search(name) else any(not (name.isdigit() and named._MANY.match(low, m.end())) for m in pattern.finditer(low))
        assert named.stands(name, low) == found, low


def test_many_names_that_begin_alike_are_looked_up_in_no_time():
    facts = [row(i, f"caroline's piece{i} of pots", f"caroline pottery class{i}", f"caroline and thing{i}") for i in range(800)]
    index = named.Index(encode)
    index.hits(facts, ())
    began = time.perf_counter()
    index.hits(facts, ["and then caroline went to see about it. "] * 24)
    assert time.perf_counter() - began < 1.0  # it took two seconds with a pattern for each


def test_the_file_loads_without_the_package():
    folder = Path(named.__file__).resolve().parent
    run = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(folder)!r}); import named; assert named.CUT"], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr


MESSAGE = "把下面这几步走完。先登到 a6000 上看看显卡空不空。然后把数据拷过去，再开训练。跑完告诉我一声。"


@pytest.fixture
def asked(judged, monkeypatch):  # noqa: F811
    """The memory before a judge that knows names: rows: what it says of them; named(): what it was asked of them."""
    inner, judged.rows = judged.provider.transport, []

    def transport(route, body, timeout):
        out = inner(route, body, timeout)
        if route == "/judge" and "named" in body:
            out = {**out, "named": judged.rows}
        return {**out, "named": named.VERSION} if route == "/health" else out

    monkeypatch.setattr(judged.provider, "transport", transport)
    judged.provider._judge_health_until = 0.0
    judged.named = lambda: [body["named"] for route, body in judged.sent if route == "/judge" and "named" in body]
    return judged


def test_a_name_brings_its_fact_beside_what_the_message_has(asked):
    fact = add_fact(asked.memory, "Zebra unrelated wording kept apart.")
    asked.rows = [{"query": 1, "fact_id": fact, "strict": 5.0}]
    assert fact in asked.ask(MESSAGE, before="")["fact_ids"]
    body = asked.named()[0]
    assert body["sentences"] == pieces.split(MESSAGE) and body["texts"][1].startswith("先登到 a6000 上") and body["k"] == named.MOST
    asked.ask(MESSAGE, before="")
    assert fact in asked.named()[1]["skip"]  # given a turn before: its place goes to another
    assert len([1 for route, _ in asked.sent if route == "/judge"]) == 2  # nothing is asked a second time


@pytest.mark.parametrize("strict", [3.0, float("nan"), -3.0])  # no word in common: 3.2
def test_a_weak_reading_gives_nothing(asked, strict):
    fact = add_fact(asked.memory, "Zebra unrelated wording kept apart.")
    asked.rows = [{"query": 1, "fact_id": fact, "strict": strict}]
    assert fact not in asked.ask(MESSAGE, before="")["fact_ids"]


def test_rows_out_of_form_take_nothing_from_the_recall(asked):
    fact = add_fact(asked.memory, "Zebra unrelated wording kept apart.")
    asked.facts, asked.rows = [{"fact_id": fact, "cos": .9, "rank": 0, "strict": 6.0}], [{"query": 99}]
    found = asked.ask(MESSAGE, before="")
    assert found["fact_ids"] == [fact] and not found["degraded"]


def test_a_slow_judge_is_not_given_more_to_read(asked):
    asked.provider._judge_slow = time.monotonic() + 60
    asked.ask(MESSAGE, before="")
    assert asked.named() == []


def test_a_sidecar_that_does_not_know_names_is_not_asked(judged):  # noqa: F811
    judged.ask(MESSAGE, before="")
    assert not [1 for route, body in judged.sent if "named" in (body or {})]
