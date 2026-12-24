"""A long message's sentences (engine/semantic/pieces.py) and the sidecar's reading of them, without a model."""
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
