"""The second round of a wide recall (engine/semantic/widen.py): the words on their own, then through the core with a
scripted sidecar."""
import time

import numpy as np
import pytest

from agents_memory_ledger import config as settings
from agents_memory_ledger.engine.semantic import wide_judge, wide_recall, widen
from conftest import add
from test_core import semantic_memory
from test_wide_recall import asked


def vectors(words):
    """ferry and boat mean nearly the same; every other word stands alone."""
    out = {}
    for word in words:
        place = {"boat": "ferry", "渡轮": "ferry"}.get(word, word)
        out[word] = np.eye(1, 512, sum(place.encode()) % 512, dtype=np.float32)[0]
    return out


def test_chinese_is_split_into_words_and_names_in_it_stand_alone():
    words = widen.tokens("用keyring保存服务器的密碼")
    assert "keyring" in words and "服务器" in words and "密码" in words
    assert widen.telling("密码")
    assert not any(map(widen.telling, ("的", "of", "2026")))


@pytest.mark.parametrize("texts, question", [
    ({1: "Mira hid the brass key under the orchid", 2: "The orchid stands in the north greenhouse", 3: "Tax is due"},
     "Where is the key?"),
    ({1: "备用钥匙压在兰花盆底下", 2: "兰花放在北边的温室", 3: "五月报税"}, "钥匙在哪"),
])
def test_a_rare_word_of_the_best_fact_leads_to_the_next_one(texts, question):
    assert widen.Widener(vectors).more(question, texts, {1: 4.0}, vectors) == [2]


@pytest.mark.parametrize("question", ["When does the boat leave?", "渡轮几点开"])
def test_a_word_that_means_the_same_finds_the_fact_once_the_store_is_learned(question):
    texts = {1: "Bakery opens early", 2: "The ferry goes at seven", 3: "Tax is due"}
    widener = widen.Widener(vectors)
    first = widener.more(question, texts, {1: -5.0}, vectors)
    with widener._learning:  # the store's words are learned in the background
        pass
    assert first == [] and 2 in widener.more(question, texts, {1: -5.0}, vectors)
    widener.more(question, {1: texts[1], 3: texts[3]}, {1: -5.0}, vectors)
    with widener._learning:
        pass
    assert "ferry" not in widener._vectors  # the fact is gone, and its words with it


def test_a_store_that_was_read_whole_and_vectors_that_fail_add_nothing_and_break_nothing():
    def broken(words):
        raise OSError("no sidecar")

    texts = {1: "the brass key under the orchid", 2: "the orchid in the greenhouse"}
    assert widen.Widener(broken).more("key", texts, {1: 1.0, 2: 0.0}, broken) == []
    assert widen.Widener(broken).more("key", texts, {1: 1.0}, broken) == [2]


def test_the_switch_needs_the_wide_pool(tmp_path):
    def given(text):
        (tmp_path / "memory.toml").write_text(text, encoding="utf-8")
        return settings.engine_settings(settings.load(tmp_path, {}))

    assert "semantic_expand" not in given("version = 1\n[recall]\nexplicit_expand = true\n")
    assert "semantic_expand" not in given("version = 1\n[recall]\nexplicit_wide = true\nexplicit_expand = false\n")
    assert given("version = 1\n[recall]\nexplicit_wide = true\n")["semantic_expand"] is True


@pytest.mark.parametrize("on, second, least", [(True, "read", 14), (True, "failed", 14), (True, "another judge", 14),
                                               (False, "", 14), (True, "", 15)])  # the store holds 14 facts
def test_a_search_reads_a_second_round_and_keeps_the_first_when_it_fails(tmp_path, monkeypatch, on, second, least):
    monkeypatch.setattr(widen, "LEAST", least)
    memory, sidecar, key = semantic_memory(tmp_path, judge=True)
    try:
        pot = add(memory, "The glasshouse with the orchid pots has a new lock.", ["glasshouse lock"])
        for n in range(12):  # the pool does not hold the whole store
            add(memory, f"Invoice {n} was paid by the harbour office.", [f"invoice {n}"])
        provider, profile = memory.provider, wide_judge.INSTINCT[1]
        provider._wide = True
        provider._widener = widen.Widener(vectors) if on else None
        provider._judge_health_until = float("inf")
        provider._judge_health = dict(ok=True, device="cuda", judge=True, judge_profile=profile,
                                      judge_adapter_sha256="e2", wide_profile=profile, wide_adapter_sha256=None,
                                      wide_prefilter=None)
        said = dict(judge_profile=profile, judge_adapter_sha256=None, wide_prefilter=None)
        monkeypatch.setattr(provider._widener or widen.Widener(None), "more", lambda *a: [pot])
        sent = []

        def transport(route, body, timeout):
            if route != "/wide":
                return {"remaining": 0}
            sent.append((body["ids"], body["k"]))
            if len(sent) == 1:
                return {**said, "pool": 1, "facts": [{"fact_id": key, "strict": 2.0}]}
            if second == "failed":
                raise TimeoutError()
            return {**said, "pool": 1, "facts": [{"fact_id": pot, "strict": 4.0}],
                    **({"judge_adapter_sha256": "e3"} if second == "another judge" else {})}

        monkeypatch.setattr(provider, "transport", transport)
        monkeypatch.setattr(wide_recall, "dense_budget", lambda *a: 0)
        found = asked(memory)
        assert found["fact_ids"] == ([pot, key] if second == "read" else [key]), found
        assert found["stages"]["judge"] == "ran" and not found["degraded"]
        assert sent[1:] == ([([pot], 0)] if second else [])
    finally:
        memory.close()
        sidecar.close()
