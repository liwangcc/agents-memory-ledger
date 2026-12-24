"""A long message's sentences (engine/semantic/pieces.py) and the sidecar's reading of them, without a model."""
import json
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest

from agents_memory_ledger.engine.semantic import pieces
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


def add(rows, message="阳台的绿萝多久浇水？顺便推荐三首歌。", shown=(), identity=KNOWN, asked=None, fits=lambda s, f, strict: True):
    return pieces.added(provider(rows, [] if asked is None else asked), message, list(shown), lambda i: {"fact_id": i}, fits,
                        identity, 1.0)


def test_a_sentence_brings_a_fact_the_whole_did_not():
    row = lambda i, strict, rank=0: {"query": 0, "fact_id": i, "rank": rank, "strict": strict}
    assert add([row(1, 2.0), row(2, 6.0), row(3, -4.0)]) == [2, 1]
    assert add([row(1, 2.0), row(2, 6.0)], shown=[2]) == [1]
    assert add([row(1, 6.0)], shown=[2, 3, 4, 5, 6]) == []
    assert add([row(1, 6.0)], fits=lambda s, f, strict: False) == []
    assert add([row(1, 6.0), row(2, 5.0)], fits=lambda s, f, strict: strict > 5.5) == [1]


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
    assert server.judge_message("the whole message", [], 0, .9, sentences, 3) == ([], 12, [])
    logged = []
    monkeypatch.setattr(server, "log", logged.append)
    code, answer = post(pieces=["a sentence no vector can be made of", "one question"], pairs=3)
    assert code == 200 and answer["pieces"] == [] and (answer["facts"], answer["total"]) == (rows, total)  # the whole stands
    assert "sentences not read: KeyError" in logged[0] and "no vector" not in "".join(logged)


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
