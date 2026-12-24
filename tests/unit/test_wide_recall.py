"""Wide recall (engine/semantic/wide_recall.py): a recall the model asked for reads a deeper pool and shows the
facts close to the judge's best. The rule on its own, then through the core with a scripted sidecar."""
import math

import pytest

from agents_memory_ledger.engine.semantic import wide_recall
from conftest import add
from test_core import BY_WORDS, semantic_memory

BARE_2B = ("instinct-2b-bf16", None)
GAP, FLOOR = 2.0, -1.0  # the rule's own tests: a gap and a floor of their own, whatever a judge's row says
SAYS = {"judge_profile": BARE_2B[0], "judge_adapter_sha256": BARE_2B[1]}


def rows(**strict):
    return [{"fact_id": int(k[1:]), "strict": v} for k, v in strict.items()]


def decide(answer, addable=lambda _: True):
    return wide_recall.decide(answer, addable, GAP, FLOOR)


def test_the_facts_close_to_the_best_are_shown_in_the_judges_order():
    shown, listed = decide(rows(f1=1.0, f2=4.5, f3=2.6, f4=2.4, f5=-0.5, f6=-3.0))
    assert shown == [2, 3]  # 2.4 is more than the gap under 4.5
    assert listed == [4, 1]  # the next best, down to the pointers' floor; -3.0 is under it


def test_five_at_most_and_none_under_the_floor():
    many = rows(**{f"f{n}": 5.0 - n / 10 for n in range(1, 9)})
    assert decide(many)[0] == [1, 2, 3, 4, 5]
    assert decide(rows(f1=-1.5, f2=-2.0)) == ([], [])
    assert decide(rows(f1=-0.9))[0] == [1]
    assert wide_recall.decide(rows(f1=-1.5, f2=-2.0), lambda _: True, GAP)[0] == [1, 2]  # a judge without a floor


def test_a_fact_the_base_refuses_gives_its_place_and_the_gap_starts_at_the_best_one_shown():
    shown, listed = decide(rows(f1=6.0, f2=3.5, f3=1.6, f4=1.4), lambda fact: fact != 1)
    assert shown == [2, 3] and listed == [1, 4]  # the wrapper screens the pointers itself


def test_the_last_place_asks_for_a_closer_reading_than_the_others_and_never_a_farther_one():
    def shown(*strict):
        return len(wide_recall.decide(rows(**{f"f{n}": v for n, v in enumerate(strict)}), lambda _: True, 3.0, None, (2.0, .1))[0])

    assert shown(4.0, 3.9, 3.8, 3.7, 1.7) == 5 and shown(4.0, 3.9, 3.8, 3.7, 1.5) == 4  # 2 + .1 * 4 under the best
    assert shown(4.0, 3.9, 3.8, 1.1) == 4 and shown(4.0, 3.9, 1.1) == 3 and shown(4.0, 1.1) == 2  # the others: the gap
    assert shown(12.0, 11.9, 11.8, 11.7, 9.1) == 5 and shown(12.0, 11.9, 11.8, 11.7, 8.9) == 4  # not 3.2: the gap stays the most
    refused = wide_recall.decide(rows(f1=4.0, f2=3.9, f3=3.8, f4=3.7, f5=1.5), lambda fact: fact != 2, 3.0, None, (2.0, .1))[0]
    assert refused == [1, 3, 4, 5]  # a place is one that was given, not one that was read


@pytest.mark.parametrize("profile, prefilter, given", [
    ("instinct-2b-int8", None, 4), ("instinct-2b-int8", "hs-rerank-1", 5), ("instinct-2b-bf16", None, 5)])
def test_only_the_judge_measured_for_it_holds_the_last_place_closer(tmp_path, monkeypatch, profile, prefilter, given):
    memory, sidecar, facts = wide_memory(tmp_path, monkeypatch)
    try:
        facts = [*facts, add(memory, "The spare fuse hangs behind the workshop door."), add(memory, "Bread is ordered on Thursdays.")]
        provider = memory.provider
        provider._wide_hs = bool(prefilter)
        provider._judge_health.update(judge_profile=profile, judge_adapter_sha256="e2", wide_profile=profile,
                                      wide_adapter_sha256=None, wide_prefilter=prefilter)
        answer = dict(judge_profile=profile, judge_adapter_sha256=None, wide_prefilter=prefilter, pool=5,
                      facts=[{"fact_id": f, "strict": s} for f, s in zip(facts, (4.0, 3.9, 3.8, 3.7, 1.5), strict=True)])
        monkeypatch.setattr(provider, "transport", lambda route, *a: answer if route == "/wide" else {"remaining": 0})
        found = asked(memory)
        assert found["stages"]["judge"] == "ran" and found["fact_ids"] == facts[:given], found
    finally:
        memory.close()
        sidecar.close()


def test_unusable_readings_are_left_out():
    answer = rows(f1=2.0) + [{"fact_id": 2}, {"fact_id": 3, "strict": math.nan}, {"fact_id": 4, "strict": "9"}]
    assert decide(answer) == ([1], [])


@pytest.mark.parametrize("facts, depth", [(0, 0), (3, 3), (10, 10), (100, 10), (200, 14), (300, 21), (600, 40), (5000, 40)])
def test_the_depth_is_a_share_of_the_store_between_two_bounds(facts, depth):
    assert wide_recall.dense_budget(facts) == depth


def test_a_judge_is_known_by_its_profile_and_adapter():
    assert wide_recall.rule_of(SAYS) == wide_recall.RULES[BARE_2B]
    assert wide_recall.rule_of({"judge_profile": BARE_2B[0]}) is None  # an older sidecar: it may hold an adapter
    assert wide_recall.rule_of({**SAYS, "judge_adapter_sha256": "an adapter nobody measured"}) is None


def wide_memory(tmp_path, monkeypatch, wide=True, device="cuda", says=SAYS):
    from agents_memory_ledger import core
    settings = core.Memory.__init__

    def with_wide(self, root, given=None, **kwargs):
        settings(self, root, {**(given or {}), "semantic_wide": wide}, **kwargs)

    monkeypatch.setattr(core.Memory, "__init__", with_wide)
    memory, sidecar, key = semantic_memory(tmp_path, judge=True)
    other = add(memory, "The harbour ferry leaves at seven from the east pier.", ["ferry timetable"])
    third = add(memory, "Mira keeps the seed catalogue in the potting shed drawer.", ["seed catalogue"])
    sidecar.asked.clear()
    provider = memory.provider
    provider._judge_health = {"ok": True, "judge": True, "device": device, **says}
    provider._judge_health_until = float("inf")
    return memory, sidecar, (key, other, third)


def scripted(key, other, third):
    """The ranks, with the word block's fact read; then the readings of the two closest facts."""
    return [{**SAYS, "facts": [{"fact_id": key, "cos": 0.7, "rank": 0, "strict": 1.0},
                               {"fact_id": other, "cos": 0.5, "rank": 1}, {"fact_id": third, "cos": 0.4, "rank": 2}]},
            {"facts": [{"fact_id": other, "strict": 6.0}, {"fact_id": third, "strict": 1.5}]}]


def asked(memory, session="asked"):
    return memory.recall(BY_WORDS, agent="synthetic", session_id=session, source="explicit")


def test_a_recall_the_model_asked_for_reads_the_closest_facts_too(tmp_path, monkeypatch):
    memory, sidecar, (key, other, third) = wide_memory(tmp_path, monkeypatch)
    try:
        sidecar.answers["/judge"] = scripted(key, other, third)
        sent = []
        route = memory.provider.transport
        monkeypatch.setattr(memory.provider, "transport", lambda *a: sent.append(a[:2]) or route(*a))
        found = asked(memory)
        assert found["fact_ids"] == [other] and found["stages"]["judge"] == "ran" and not found["degraded"], found
        first, second = [body for path, body in sent if path == "/judge"]
        assert first == {"query": BY_WORDS, "ids": [key], "k": 3, "min_trust": 0.3}  # a store of three: all of it
        assert second == {"query": BY_WORDS, "ids": [other, third], "k": 0, "scores_only": True, "min_trust": 0.3}
        assert f"#{third}=" in found["block"] and f"#{key}=" in found["block"]  # passed over, listed
        assert "(by meaning)" in found["block"]  # the ferry shares no word with the message
        sidecar.answers["/judge"] = scripted(key, other, third)
        again = asked(memory)  # the fact shown a moment ago gives its place: the gap starts at the next one
        assert again["fact_ids"] == [third, key] and f"#{other}=" not in again["block"], again
    finally:
        memory.close()
        sidecar.close()


@pytest.mark.parametrize("search", ["ferry", "渡船时刻", "FK28 口径"])  # too short for a turn's lookup
def test_one_word_is_enough_for_a_search_the_model_asked_for(tmp_path, monkeypatch, search):
    memory, sidecar, (key, other, third) = wide_memory(tmp_path, monkeypatch)
    try:
        sidecar.answers["/judge"] = scripted(key, other, third)
        found = memory.recall(search, agent="synthetic", session_id="short", source="explicit")
        assert found["fact_ids"] == [other] and found["stages"]["judge"] == "ran", found
        assert sidecar.asked == ["/sync", "/judge", "/judge"] and sidecar.sent["/judge"]["scores_only"] is True
        del sidecar.asked[:]
        memory.recall(search, agent="synthetic", session_id="turn", source="person")
        assert sidecar.asked.count("/judge") <= 1  # a person's turn keeps a turn's rule: no deeper pool
    finally:
        memory.close()
        sidecar.close()


@pytest.mark.parametrize("wide, device, source, says", [
    (True, "cuda", "person", SAYS), (False, "cuda", "explicit", SAYS), (True, "cpu", "explicit", SAYS),
    (True, "cuda", "explicit", {"judge_profile": "standard", "judge_adapter_sha256": "an adapter nobody measured"}),
    (True, "cuda", "explicit", {"judge_profile": BARE_2B[0]})])
def test_every_other_recall_is_laid_out_as_before(tmp_path, monkeypatch, wide, device, source, says):
    memory, sidecar, (key, _, _) = wide_memory(tmp_path, monkeypatch, wide, device, says)
    try:
        found = memory.recall(BY_WORDS, agent="synthetic", session_id="usual", source=source)
        assert found["fact_ids"] == [key] and sidecar.lookups() == ["/judge"], found
        assert "scores_only" not in sidecar.sent["/judge"] and sidecar.sent["/judge"]["k"] == 10
    finally:
        memory.close()
        sidecar.close()


def test_readings_that_do_not_arrive_leave_what_the_judge_read(tmp_path, monkeypatch):
    memory, sidecar, (key, other, third) = wide_memory(tmp_path, monkeypatch)
    try:
        sidecar.answers["/judge"] = [scripted(key, other, third)[0], {"facts": [{"fact_id": 10**6, "strict": 9.0}]}]
        found = asked(memory)
        assert found["fact_ids"] == [key] and found["stages"]["judge"] == "ran" and not found["degraded"], found
        sidecar.answers["/judge"] = [scripted(key, other, third)[0], (500, {})]
        failed = asked(memory, "another")
        assert failed["fact_ids"] == [key] and failed["stages"]["judge"] == "ran", failed
    finally:
        memory.close()
        sidecar.close()


@pytest.mark.parametrize("first", [{**SAYS, "facts": None}, (500, {}),
                                   {"judge_profile": "standard", "judge_adapter_sha256": "another judge", "facts": []}])
def test_a_first_answer_of_no_use_leaves_the_usual_layout_and_no_pause(tmp_path, monkeypatch, first):
    memory, sidecar, (key, _, _) = wide_memory(tmp_path, monkeypatch)
    try:
        usual = {"facts": [{"fact_id": key, "cos": 0.9, "rank": 0, "strict": 5.0}]}
        sidecar.answers["/judge"] = [first, usual]
        found = asked(memory)
        assert found["fact_ids"] == [key] and found["stages"]["judge"] == "ran" and not found["degraded"], found
        assert sidecar.lookups() == ["/judge", "/judge"] and sidecar.sent["/judge"]["k"] == 10
        assert memory.provider._judge_paused == 0.0  # a person's next turn still has its judge
    finally:
        memory.close()
        sidecar.close()


@pytest.mark.parametrize("query, what", [
    ("ferry", "word"), ("渡船时刻", "word"), ("commit_msg.py", "word"), (" 渡船 ", "word"), ("FK28口径", "word"),
    ("harbour ferry winter times", "words"), ("渡船 冬季 时刻表", "words"), ("渡船时刻表", "words"), ("staging port v2.1", "words"),
    ("when does the ferry leave", ""), ("ferry times?", ""), ("The ferry leaves at ten.", ""), ("渡船几点开呢", ""),
    ("tell me about the ferry", ""),
    ("渡船时刻表冬天的那一版", ""), ("one two three four five six seven", ""), ("", ""),
    *((q, "") for q in ("几点开会", "端口多大", "为何用Redis", "能否合并", "何时发版", "渡船几点开", "多久备份一次", "要不要写测试", "谁负责发布",
                        "数据库用哪个", "有没有备份", "有无 备份", "啥时候发版", "咋部署", "怎么回滚", "备份了吗", "是不是周五", "会多贵", "发版了没", "怎样部署", "红色还是蓝色")),
    *((q, "") for q in ("whats the port", "don't use tabs", "who owns billing", "why redis", "where's the log", "should cache")),
    *((q, "words") for q in ("content agent deployment", "不锈钢 价格", "多语言 支持", "user prefers dark mode", "no-reply sender"))])
def test_words_are_told_from_a_sentence(query, what):
    assert wide_recall.keywords(query) == what


def test_what_follows_the_best_of_a_one_word_search_has_a_floor_of_its_own():
    rows = [{"fact_id": n, "strict": s} for n, s in enumerate((-1.2, -1.5, -1.6, -2.0), 1)]
    assert wide_recall.decide(rows, lambda _: True, 3.0, -2.5)[0] == [1, 2, 3, 4]
    assert wide_recall.decide(rows, lambda _: True, 3.0, -2.5, rest=-1.5)[0] == [1, 2]
    assert wide_recall.decide(rows[3:], lambda _: True, 3.0, -2.5, rest=-1.5)[0] == [4]  # the best one keeps the judge's floor
    assert wide_recall.decide(rows, lambda fact: fact != 1, 3.0, -2.5, rest=-1.5)[0] == [2]  # best is the first one shown


@pytest.mark.parametrize("search, profile, prefilter, deep, given", [
    ("ferry", "instinct-2b-int8", None, 20, 1), ("harbour ferry", "instinct-2b-int8", None, 10, 2),
    ("When does the ferry leave?", "instinct-2b-int8", None, 10, 3),
    # not measured: a search by words is one like any other. hs alone has no floor and a gap of 6.
    ("ferry", "instinct-2b-bf16", None, 10, 3), ("ferry", "instinct-2b-int8", "hs-rerank-1", 10, 3), ("ferry", "hs-rerank-1", None, 10, 3)])
def test_a_search_by_words_through_the_wide_route(tmp_path, monkeypatch, search, profile, prefilter, deep, given):
    solo = profile == "hs-rerank-1"
    memory, sidecar, facts = wide_memory(tmp_path, monkeypatch)
    try:
        for n in range(25):
            add(memory, f"Synthetic note number {n} says that parcel {n} waits on shelf {n}.")
        provider, sent = memory.provider, []
        provider._wide_hs, provider._judge = solo or bool(prefilter), not solo
        provider._judge_health.update(judge=not solo, judge_profile=profile, judge_adapter_sha256="e2", wide_profile=profile,
                                      wide_adapter_sha256=None, wide_prefilter=prefilter)

        def transport(route, body, timeout):
            if route != "/wide":
                return {"remaining": 0}
            sent.append(body["k"])
            pool = len(set(body["ids"])) + body["k"]
            others = [f for f in dict.fromkeys([*body["ids"], *range(1, 60)]) if f not in facts]
            read = [*zip(facts, (0.0, -1.8, -2.2), strict=True), *((f, -9.0) for f in others)]
            return dict(judge_profile=profile, judge_adapter_sha256=None, wide_prefilter=prefilter, pool=pool,
                        facts=[{"fact_id": f, "strict": s} for f, s in read[:min(pool, 20) if prefilter else pool]])

        monkeypatch.setattr(provider, "transport", transport)
        found = memory.recall(search, agent="synthetic", session_id="s", source="explicit")
        assert found["stages"]["judge"] == "ran" and sent[0] == deep and len(found["fact_ids"]) == given, (sent, found)
    finally:
        memory.close()
        sidecar.close()


@pytest.mark.parametrize("search, deep, given", [("ferry", 20, 1), ("harbour ferry", 10, 2), ("When does the ferry leave?", 10, 3)])
def test_a_search_by_words_shows_less_beside_the_best_and_one_word_reads_deeper(tmp_path, monkeypatch, search, deep, given):
    says = {**SAYS, "judge_profile": "instinct-2b-int8"}
    memory, sidecar, (key, other, third) = wide_memory(tmp_path, monkeypatch, says=says)
    try:
        for n in range(25):
            add(memory, f"Synthetic note number {n} says that parcel {n} waits on shelf {n}.")
        sidecar.answers["/judge"] = {**says, "facts": [{"fact_id": other, "cos": .5, "rank": 0, "strict": 0.0},
                                                       {"fact_id": key, "cos": .4, "rank": 1, "strict": -1.8},
                                                       {"fact_id": third, "cos": .3, "rank": 2, "strict": -2.2}]}
        found = memory.recall(search, agent="synthetic", session_id="s", source="explicit")
        assert sidecar.sent["/judge"]["k"] == deep and len(found["fact_ids"]) == given, found
    finally:
        memory.close()
        sidecar.close()
