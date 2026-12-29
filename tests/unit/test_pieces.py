"""A long message's sentences (engine/semantic/pieces.py) and the sidecar's reading of them, without a model."""
import json
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest

from agents_memory_ledger.engine.semantic import judged_recall, pieces
from conftest import add as add_fact
from test_sidecar_judge import server  # noqa: F401  the fixture

KNOWN = dict(zip(("judge_profile", "judge_adapter_sha256"), next(iter(pieces.CUT))))


def test_split_keeps_quotes_numbers_and_short_scraps_together():
    assert pieces.split("他说“周五前交。别拖！”然后走了。第二句话在这。") == ["他说“周五前交。别拖！”然后走了。", "第二句话在这。"]
    assert pieces.split("Take 3.5 mg, e.g. at noon. Ask Dr. Lee first.") == ["Take 3.5 mg, e.g. at noon.", "Ask Dr. Lee first."]
    assert pieces.split("好。明天几点开会？") == ["好。明天几点开会？"]


def test_a_message_with_no_mark_but_commas_is_cut_into_stretches():
    typed = "对,开始把,先修误召回,一定要协调好这超时和精排的使用,不要静默失败,计算刚启动多等10秒5秒也可以,而且最好就伴随agent一起启动最好了"
    assert pieces.split(typed) == ["对,开始把,先修误召回,一定要协调好这超时和精排的使用,", "不要静默失败,计算刚启动多等10秒5秒也可以,",
                                   "而且最好就伴随agent一起启动最好了"]
    for whole in ("明天下雨的话,就不去了,改天再说", "预算是1,200,000元左右然后其余的部分等我和财务对完账以后再告诉你具体是多少钱行不行"):
        assert pieces.split(whole) == [whole]
    marked = "阳台的绿萝,如果是冬天的话,多久浇一次水比较合适?顺便推荐三首歌,要安静一点的,适合晚上听。"
    assert pieces.split(marked) == [marked[:marked.index("?") + 1], marked[marked.index("?") + 1:]]


def test_two_sentences_in_a_row_are_one_text_too():
    """As they stand in the message: "几点出发？" is too short for a lookup of its own, not for one with what it is about."""
    look = lambda message, asks=lambda s: len(s) > 6: pieces.lookups(SimpleNamespace(_asks=asks), message, KNOWN)
    trip, code, report = "周五我要去见海外客户。", "谢谢，刚才那段代码跑通了。", "另外帮我把周报的格式调一下。"
    assert look(f"{code}{trip}几点出发？{report}") == ([code, trip, report], ["几点出发？"], [
        (code + trip, 0, 1), (f"{trip}几点出发？", 1, 3), (f"几点出发？{report}", 3, 2)])
    assert look("Hi there, all. Yes. " + "One more thing. ")[2] == [("Hi there, all. Yes.", 0, 2), ("Yes. One more thing.", 2, 1)]
    assert look(f"{trip}几点出发？") == ([trip], ["几点出发？"], [])  # two sentences are the whole message
    assert look(trip) == ([], [], []) and look(f"{trip}{code}{report}", lambda s: False)[::2] == ([], [])
    assert look(f"{trip}{'长' * 495}。{report}")[2] == []  # too long to be judged
    assert pieces.lookups(SimpleNamespace(_asks=lambda s: True), f"{trip}{code}{report}", {"judge_profile": "standard"}) == ([], [], [])


def test_split_is_bounded_whatever_the_message():
    for text in ("这是一句完整的话。" * 5000, "x" * 50000, "a line of a log\n" * 5000):
        parts = pieces.split(text)
        assert 1 <= len(parts) <= pieces.MOST and all(len(p) <= 500 for p in parts)


def test_the_sidecar_takes_as_many_sentences_as_a_message_is_cut_into(server):  # noqa: F811
    assert f"len(queries) > {pieces.MOST} or" in open(server.__file__, encoding="utf-8").read()


def provider(rows, asked):
    def sidecar(route, body, seconds):
        asked.append((route, body))
        if isinstance(rows, Exception):
            raise rows
        return {"facts": rows}
    return SimpleNamespace(_sem_total_cap=5, _sem_min_trust=.3, _min_coverage=.3, _sidecar=sidecar, _asks=lambda s: len(s) > 4,
                           _retriever=SimpleNamespace(relevant=lambda q, fs, c: []))


def add(rows, message="阳台的绿萝多久浇水？顺便推荐三首歌。", shown=(), identity=KNOWN, asked=None, fits=lambda s, f, strict: True, **more):
    return pieces.added(provider(rows, [] if asked is None else asked), message, list(shown), lambda i: {"fact_id": i}, fits,
                        identity, 1.0, **more)


def test_a_sentence_brings_a_fact_the_whole_did_not():
    row = lambda i, strict, rank=0: {"query": 0, "fact_id": i, "rank": rank, "strict": strict}
    assert add([row(1, 2.0), row(2, 6.0), row(3, -4.0)]) == [2, 1]
    assert add([row(1, 2.0), row(2, 6.0)], shown=[2]) == [1]
    assert add([row(1, 6.0)], shown=[2, 3, 4, 5, 6]) == []
    assert add([row(1, 6.0)], fits=lambda s, f, strict: False) == []
    assert add([row(1, 6.0), row(2, 5.0)], fits=lambda s, f, strict: strict > 5.5) == [1]


def test_two_in_a_row_bring_what_neither_did_from_a_surer_reading():
    """Probability .45 for a fact that is not the closest: enough for a sentence, not for two in a row."""
    row, sure = lambda i, strict, query=0: {"query": query, "fact_id": i, "rank": 1, "strict": strict}, judged_recall.probability
    assert .40 < sure(3.6, False, False) < pieces.JOINED < sure(4.2, False, False)
    seen, read = [], lambda strict: (["First.", "Second.", "Third."], [row(1, strict), row(2, 3.0)])
    bring = lambda *rows, one=3.0, **k: add(None, read=read(one), two=(["First. Second.", "Second. Third."], list(rows)), **k)
    assert bring() == [] and bring(one=3.6) == [1] and bring(row(2, 3.6), row(3, 3.6)) == []
    assert bring(row(2, 4.2, 1), row(3, 4.6)) == [3, 2] and bring(row(1, 9.0), one=3.6) == [1]
    assert bring(row(2, 4.2, 1), fits=lambda text, f, strict: seen.append(text) or True) == [2] and seen == ["Second. Third."]
    assert add(None, read=read(3.6), two=(["First. Second."], None)) == [1]  # a sidecar that does not read them
    assert add(None, read=([], None), two=([], None)) == []


def test_two_in_a_row_bring_another_fact_only_when_the_judge_is_sure():
    """The closest fact at a reading of 3, probability .86: enough where nothing else was found, not beside what the
    message or one of its sentences found."""
    row, two = lambda i, strict: {"query": 0, "fact_id": i, "rank": 0, "strict": strict}, ["First. Second."]
    nothing, found = (["First.", "Second."], [row(1, -9.0)]), (["First.", "Second."], [row(1, 0.0)])
    assert pieces.JOINED < judged_recall.probability(3.0, False, True) < pieces.BESIDE < judged_recall.probability(4.0, False, True)
    for strict, alone, beside in ((3.0, [2], []), (4.0, [2], [2])):
        assert add(None, read=nothing, two=(two, [row(2, strict)])) == alone
        assert add(None, read=nothing, two=(two, [row(2, strict)]), shown=[7]) == beside
        assert sorted(add(None, read=found, two=(two, [row(2, strict)]))) == [1, *beside]
        lately = set()  # what the sentence found was given a turn before: not given again, and found all the same
        again = lambda s, f, x: f["fact_id"] != 1 or lately.add(1) or False
        assert add(None, read=found, two=(two, [row(2, strict)]), fits=again, lately=lately) == beside


def test_a_judge_may_have_its_own_two_limits_for_two_in_a_row(monkeypatch):
    row, two = lambda strict: {"query": 0, "fact_id": 2, "rank": 0, "strict": strict}, ["First. Second."]
    bring = lambda strict, **k: add(None, read=(["First."], [{"query": 0, "fact_id": 1, "rank": 0, "strict": -9.0}]), two=(two, [row(strict)]), **k)
    assert pieces.JOINED < judged_recall.probability(0.5, False, True) < .70 and .80 < judged_recall.probability(3.0, False, True) < pieces.BESIDE
    assert bring(0.5) == [2] and bring(3.0, shown=[7]) == []
    monkeypatch.setitem(pieces.TWO, tuple(KNOWN.values()), (.70, .80))
    assert bring(0.5) == [] and bring(3.0, shown=[7]) == [2]


def test_what_a_turn_before_gave_counts_as_found(memory, monkeypatch):
    """Two turns about one thing: its fact is given in the first; in the second nothing is, so what is merely near it
    does not come in through two sentences in a row."""
    provider = memory.provider
    ids = [add_fact(memory, text) for text in ("Marisol is the name of the rowing boat.", "The rowing club closes at nine.")]
    row = lambda fact, strict, **more: {"fact_id": fact, "rank": 0, "strict": strict, **more}
    monkeypatch.setattr(provider, "transport", lambda route, body, timeout: {
        "facts": [row(ids[0], 6.0, cos=.6)], **KNOWN, "pieces": [], "joined": [row(ids[1], 3.0, query=0)]})
    monkeypatch.setattr(provider, "_judge", True)
    monkeypatch.setattr(provider, "_two_hop", False)
    monkeypatch.setattr(provider, "_judge_status", lambda: {"ok": True, "judge": True, "device": "cuda", **KNOWN})
    provider._turn.message = message = "Thanks, that worked well. Getting the rowing boat ready. Is there anything I forgot?"
    ask = lambda turn: [f["fact_id"] for f in provider._judge_block(message, "s", turn, [], ([], set()), {})[0]]
    assert ask(1) == [ids[0]]
    monkeypatch.setattr(provider, "_not_recent", lambda key, f, turn: f["fact_id"] != ids[0])
    assert ask(2) == []


@pytest.mark.parametrize("change", [dict(message="阳台的绿萝多久浇水？"), dict(identity={"judge_profile": "standard"})])
def test_one_sentence_or_an_unmeasured_judge_asks_nothing(change):
    asked = []
    assert add([], asked=asked, **change) == [] and asked == []


def test_a_failure_or_a_malformed_answer_adds_nothing():
    assert add(OSError("gone")) == [] and add([{"query": 7}]) == [] and add(None) == []


def test_the_sidecar_reads_only_the_closest_pairs(server, monkeypatch):  # noqa: F811
    facts = [{"fact_id": n, "content": f"Synthetic fact {n}.", "tags": "", "trust_score": .1 if n == 9 else .5} for n in range(10)]
    given = []
    monkeypatch.setattr(server, "read_facts", lambda: facts)
    monkeypatch.setattr(server, "current_vector", lambda f: None if f["fact_id"] == 8 else np.eye(10, dtype=np.float32)[f["fact_id"]])
    monkeypatch.setattr(server, "_judge_whole", lambda texts: given.extend(texts) or [float(n) for n in range(len(texts))])
    ask = np.zeros((2, 10), dtype=np.float32)
    ask[0, [3, 4, 8, 9]], ask[1, [5, 3]] = (.9, .5, 1, 1), (.8, .7)
    server.STATE.update(model=SimpleNamespace(encode=lambda texts, **_k: ask))
    rows = server.judge_pieces(["one question", "another question"], 3, .3)
    assert [(r["query"], r["fact_id"], r["rank"], r["strict"]) for r in rows] == [(0, 3, 0, 0.0), (1, 5, 0, 1.0), (1, 3, 1, 2.0)]
    assert len(given) == 3 and "one question" in given[0] and "Synthetic fact 5." in given[1]


def test_a_message_and_its_sentences_read_at_once_answer_as_one_after_the_other(server, monkeypatch):  # noqa: F811
    facts = [{"fact_id": n, "content": f"Synthetic fact {n}.", "tags": "", "trust_score": .1 if n == 9 else .5} for n in range(12)]
    held = {f["fact_id"]: v / np.linalg.norm(v) for f, v in zip(facts, np.random.default_rng(3).normal(size=(12, 8)).astype(np.float32))}
    asked = {q: held[n] + .4 * held[n - 1] for q, n in (("the whole message", 3), ("one question", 6), ("another question", 1))}
    told, reading = [], {}
    monkeypatch.setattr(server, "read_facts", lambda: facts)
    monkeypatch.setattr(server, "current_vector", lambda f: None if f["fact_id"] == 8 else held[f["fact_id"]])

    def whole(texts, alike=None):
        told.append((texts, alike))
        return [reading.setdefault(text, float(len(reading))) for text in texts]  # the same text, the same reading

    monkeypatch.setattr(server, "_judge_whole", whole)
    server.STATE.update(model=SimpleNamespace(encode=lambda texts, **_k: np.stack([asked[t] for t in texts])), device="cuda",
                        judge=(None, None, 0, 0, "cuda"), ready=True)
    sentences, answers = ["one question", "another question"], []

    def post(**body):
        data = json.dumps({"query": "the whole message", "ids": [7, 9], "k": 10, "min_trust": .3, **body}).encode()
        server.Handler.do_POST(SimpleNamespace(path="/judge", headers={"Content-Length": str(len(data))}, rfile=BytesIO(data),
                                               _send=lambda code, answer: answers.append((code, answer))))
        return answers[-1]

    code, answer = post(pieces=sentences, pairs=3)
    rows, total, near = answer["facts"], answer["total"], answer["pieces"]
    (texts, alike), = told
    assert code == 200 and "pieces" not in post()[1] and post(pieces=["x"] * 33, pairs=3)[0] == 400
    assert (rows, total) == server.rank_and_judge("the whole message", [7, 9], 10, .3)
    by = lambda row: (row["query"], row["rank"])
    assert sorted(near, key=by) == sorted(server.judge_pieces(sentences, 3, .3), key=by) and len(near) == 3
    assert sum(alike) == len(texts) == 7 + 3  # the block and the five closest, then the sentences' pairs
    groups = [texts[end - n:end] for n, end in zip(alike, np.cumsum(alike))]
    assert all(len({next(q for q in asked if q in text) for text in group}) == 1 for group in groups)
    assert server.judge_message("the whole message", [], 0, .9, sentences, 3) == ([], 12, {"pieces": []})
    logged = []
    monkeypatch.setattr(server, "log", logged.append)
    code, answer = post(pieces=["a sentence no vector can be made of", "one question"], pairs=3)
    assert code == 200 and answer["pieces"] == [] and (answer["facts"], answer["total"]) == (rows, total)  # the whole stands
    assert "sentences not read: KeyError" in logged[0] and "no vector" not in "".join(logged)


def test_two_in_a_row_are_looked_up_by_the_mean_of_their_vectors(server, monkeypatch):  # noqa: F811
    e = np.eye(6, dtype=np.float32)
    held = {1: (e[0] + e[1]) / 2 ** .5, 2: e[2], 3: .6 * e[1] + .8 * e[2], 4: e[0], 5: e[5], 6: None}
    facts = [{"fact_id": n, "content": f"Synthetic fact {n}.", "tags": "", "trust_score": .1 if n == 4 else .5} for n in held]
    monkeypatch.setattr(server, "read_facts", lambda: facts)
    monkeypatch.setattr(server, "current_vector", lambda f: held[f["fact_id"]])
    monkeypatch.setattr(server, "_judge_whole", lambda texts, alike=None: [float(len(texts))] * len(texts))
    vector = {"whole": e[5], "a": e[0], "b": e[1], "c": e[2]}
    server.STATE.update(model=SimpleNamespace(encode=lambda texts, **_k: np.stack([vector[t] for t in texts])), device="cuda",
                        judge=(None, None, 0, 0, "cuda"), ready=True)
    ab, bc = ("a b", 0, 2), ("b c", 2, 1)  # b is too short for a lookup of its own: it comes after the others
    read = lambda k, *joined: server.judge_message("whole", [], 0, .3, ["a", "c"], 3, joined, ["b"], k)[2]
    places = lambda rows: sorted((r["query"], r["rank"], r["fact_id"]) for r in rows)
    both = read(3, ab, bc)
    assert places(both["joined"]) == [(0, 0, 1), (1, 0, 3), (1, 1, 2)]  # a fact once, with the two it is closest to
    assert {r["query"] for r in both["pieces"]} == {0, 1} and places(both["pieces"]) == places(read(3)["pieces"])
    assert "joined" not in read(3) and places(read(1, ab, bc)["joined"]) == [(0, 0, 1)]
    answers = []
    for body, code in ((dict(joined=[ab], others=["b"]), 200), (dict(joined=[ab]), 400), (dict(joined=[ab], others=["b"] * 31), 400),
                       (dict(joined=[ab], others=["b"], joined_pairs=11), 400), (dict(pieces=[], others=["b", "a", "c"], joined=[ab]), 200)):
        data = json.dumps({**dict(query="whole", ids=[], k=0, pieces=["a", "c"], pairs=3, joined_pairs=2), **body}).encode()
        server.Handler.do_POST(SimpleNamespace(path="/judge", headers={"Content-Length": str(len(data))}, rfile=BytesIO(data),
                                               _send=lambda code, answer: answers.append((code, answer))))
        assert answers[-1][0] == code, body
    assert len(answers[-1][1]["joined"]) == 2 and answers[-1][1]["pieces"] == []


@pytest.mark.parametrize("known", [True, False])
def test_a_question_in_two_sentences_is_read_as_one(memory, monkeypatch, known):
    """Neither half brings the fact, the two together do; a sidecar that does not know them answers as before."""
    provider, sent = memory.provider, []
    fact = provider.store.read("SELECT fact_id FROM facts WHERE content LIKE '%telescope%'")[0]["fact_id"]
    row = lambda query, strict: {"query": query, "fact_id": fact, "rank": 0, "strict": strict}

    def transport(route, body, timeout):
        sent.append((route, body))
        return {"facts": [], **KNOWN, "pieces": [row(1, -4.0)], **({"joined": [row(1, 5.0)]} if known else {})}

    monkeypatch.setattr(provider, "transport", transport)
    monkeypatch.setattr(provider, "_judge", True)
    monkeypatch.setattr(provider, "_judge_status", lambda: {"ok": True, "judge": True, "device": "cuda", **KNOWN})
    message = "Thanks, that worked well. About the telescope I bought. Where is it?"
    provider._turn.message = message
    out = provider._judge_block(message, "s", 1, [], ([], set()), {})
    assert [f["fact_id"] for f in out[0]] == ([fact] if known else []) and [route for route, _ in sent] == ["/judge"]
    assert sent[0][1]["pieces"] == ["Thanks, that worked well.", "About the telescope I bought."]
    assert sent[0][1]["joined"] == [("Thanks, that worked well. About the telescope I bought.", 0, 1),
                                    ("About the telescope I bought. Where is it?", 1, 2)] and sent[0][1]["others"] == ["Where is it?"]
    assert sent[0][1]["joined_pairs"] == pieces.JOINED_PAIRS <= 10  # what the sidecar takes


@pytest.mark.parametrize("beside", [True, False])
def test_a_sidecar_that_reads_the_sentences_beside_the_message_is_asked_once(memory, monkeypatch, beside):
    provider, sent = memory.provider, []
    fact = provider.store.read("SELECT fact_id FROM facts WHERE content LIKE '%telescope%'")[0]["fact_id"]
    rows = [{"query": 1, "fact_id": fact, "rank": 0, "strict": 6.0}]

    def transport(route, body, timeout):
        sent.append((route, body))
        if route == "/health":
            return {"ok": True, "judge": True, "device": "cuda", "store_id": "s", **KNOWN}
        return {"facts": [], **KNOWN, **({"pieces": rows} if beside else {})} if route == "/judge" else {"facts": rows}

    monkeypatch.setattr(provider, "transport", transport)
    monkeypatch.setattr(provider, "_judge", True)
    monkeypatch.setattr(provider, "_judge_status", lambda: transport("/health", {}, 1))
    message = "Thanks, that worked well. Where did the telescope go in the end?"
    provider._turn.message = message
    out = provider._judge_block(message, "s", 1, [], ([], set()), {})
    assert [f["fact_id"] for f in out[0]] == [fact]
    assert [route for route, _ in sent] == ["/health", "/judge", *([] if beside else ["/pieces"])]
    assert sent[1][1]["pieces"] == pieces.split(message) and sent[1][1]["pairs"] == pieces.PAIRS
    provider._turn.message = ""  # an explicit search is not cut into sentences
    provider._judge_block(message, "s", 1, [], ([], set()), {})
    assert "pieces" not in sent[-1][1] and sent[-1][0] == "/judge"
