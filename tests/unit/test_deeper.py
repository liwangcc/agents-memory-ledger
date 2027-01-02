"""A deeper look for a message that got nothing (engine/semantic/deeper.py, turn_recall.Deeper), without a model."""
import json
import sqlite3
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from agents_memory_ledger import client, turn_recall
from agents_memory_ledger import config as settings
from agents_memory_ledger.adapters import codex_hook
from agents_memory_ledger.core import nothing
from agents_memory_ledger.engine.semantic import acting, deeper, judged_recall, said_before, standalone, wide_recall
from agents_memory_ledger.service import Service
from test_said_before import REPLY, judged  # noqa: F401  the fixture
from test_sidecar_judge import server  # noqa: F401  the fixture

JUDGE = dict(zip(("judge_profile", "judge_adapter_sha256"), next(iter(judged_recall.BEST))))
MESSAGE = "Put the new table in. Name it as we name them here."


@pytest.fixture
def deep(judged, monkeypatch):  # noqa: F811
    """A judge that a deeper look was measured with. reads: {(a word of the text, fact): logit}, else -9; pairs: the requests' pairs;
    says: more in its health; before_read: called with each request for readings."""
    provider, plain = judged.provider, judged.provider.transport
    judged.reads, judged.pairs, judged.says, judged.before_read, judged.pool = {}, [], {}, lambda body: None, list(judged.memory.ids)

    def transport(route, body, timeout):
        if route == "/deeper":
            judged.sent.append((route, body))
            if "read" not in body:
                return {"pool": [[i, n % len(body["sentences"]) if body["sentences"] else None] for n, i in enumerate(judged.pool)], **JUDGE}
            judged.before_read(body)
            pairs = [(text, i) for text, ids in body["read"] for i in ids]
            judged.pairs.append(pairs)
            rows = {f["fact_id"]: f for f in provider.store.read("SELECT fact_id, content, tags FROM facts")}
            return {"facts": [{"fact_id": i, "strict": max([v for (word, f), v in judged.reads.items() if f == i and word in text], default=-9.0),
                               "mark": deeper.mark(rows[i]["content"], rows[i]["tags"])} for text, i in pairs], **JUDGE, **judged.more}
        return {**plain(route, body, timeout), **JUDGE, **({"deeper": deeper.VERSION, **judged.says} if route == "/health" else {}), **judged.more}

    monkeypatch.setattr(provider, "transport", transport)
    monkeypatch.setattr(judged.memory, "_ask", transport)
    monkeypatch.setattr(turn_recall, "STILL", 0.0)
    judged.asked = lambda: [body for route, body in judged.sent if route == "/deeper"]

    def settled(session="s"):
        """Until the reading is over."""
        ends = time.monotonic() + 10
        while judged.memory.deeper._thread and time.monotonic() < ends:
            time.sleep(.005)
        assert not judged.memory.deeper._thread
    judged.settled = settled
    judged.tool = lambda session="s", **k: judged.memory.looked_deeper(agent="t", session_id=session, **k)
    return judged


def test_the_best_reading_of_all_is_handed_over_once(deep):
    umbrella, telescope, meeting = deep.memory.ids
    deep.reads = {("here.", telescope): -.5, ("table in.", umbrella): -.9, (REPLY[:20], meeting): -1.1}
    assert deep.ask(MESSAGE)["fact_ids"] == []
    deep.settled()
    found = deep.tool()
    assert found["fact_ids"] == [telescope] and "<memory-context>" in found["context"]
    plan, *reads = deep.asked()
    assert plan["sentences"] == ["Put the new table in.", "Name it as we name them here."] and plan["k"] == 3
    assert plan["behind"] == f"{said_before.kept(REPLY)}\n{MESSAGE}"
    read = [pair for pairs in deep.pairs for pair in pairs]
    assert len(read) == 9 and all(len(pairs) <= deeper.CHUNK for pairs in deep.pairs)  # each fact: whole, behind the reply, its sentence
    assert {text for text, _ in read} == {MESSAGE, f"{said_before.kept(REPLY)}\n{MESSAGE}", *plan["sentences"]}
    assert deep.tool() == nothing()  # at most once a message
    deep.facts = [{"fact_id": telescope, "cos": .9, "rank": 0, "strict": 9.0}]
    assert deep.ask("where does the second one stand now")["fact_ids"] == []  # a fact of the turn, like any other it was given


@pytest.mark.parametrize("strict, count", [(-1.0, 1), (-1.01, 0)])
def test_it_takes_the_bar_that_the_best_reading_before_a_turn_has(deep, strict, count):
    deep.reads = {("table", deep.memory.ids[1]): strict}
    deep.ask(MESSAGE), deep.settled()
    assert deep.tool()["count"] == count


def test_a_message_that_got_a_fact_or_is_nobody_s_has_no_deeper_look(deep):
    deep.facts = [{"fact_id": deep.memory.ids[0], "cos": .9, "rank": 0, "strict": 9.0}]
    assert deep.ask(MESSAGE)["count"] == 1
    deep.facts = []
    deep.ask(MESSAGE, source="explicit"), deep.ask("Process 7 has finished, put the table in", source="background"), deep.ask("ok"), deep.ask("")
    deep.ask("use sk-" + "a1B2c3D4" * 5 + " for that table")
    deep.settled()
    assert deep.asked() == [] and deep.tool() == nothing()


@pytest.mark.parametrize("message", ["Zk8mQ2vxT5bN", "it is hunter2#two", "483920", "4829 for the front door"])
def test_what_may_be_a_password_has_none(deep, message):
    deep.reads = {(message[:4], deep.memory.ids[1]): 5.0}
    deep.ask(message, before="The table is behind a login. What is the admin password?"), deep.ask(message, before="", private=True)
    deep.settled()
    assert deep.asked() == [] and deep.tool() == nothing()


def test_a_newer_message_ends_it(deep):
    deep.reads = {("table", deep.memory.ids[1]): 5.0}
    for newer in (lambda: deep.ask("thanks"), lambda: deep.ask(""), lambda: deep.ask("Process 7 finished", source="background"),
                  lambda: deep.ask("make it quick", turn_id="t-1"), lambda: deep.ask("<system-reminder>x</system-reminder>")):
        deep.ask(MESSAGE, turn_id="t-1"), deep.settled()
        assert deep.memory.deeper.ready("t:s")
        newer()
        assert deep.tool() == nothing()
        deep.memory._sessions.turns.clear()
    # while it is read: nothing more is read, and nothing kept
    reading, go = threading.Event(), threading.Event()
    deep.pairs.clear()
    deep.before_read = lambda body: (reading.set(), go.wait(10))
    deep.ask(MESSAGE)
    assert reading.wait(10)
    newer = threading.Thread(target=lambda: deep.ask("thanks"))
    newer.start(), newer.join(10)
    go.set(), deep.settled()
    assert len(deep.pairs) == 1 and deep.tool() == nothing()


def test_a_newer_message_ends_it_though_its_own_recall_fails(deep, monkeypatch):
    deep.reads = {("table", deep.memory.ids[1]): 5.0}
    deep.ask(MESSAGE), deep.settled()

    def failing(agent=""):
        raise OSError
    monkeypatch.setattr(deep.memory, "_look", failing)
    with pytest.raises(OSError):
        deep.ask("where is the red umbrella beside the garden gate")
    assert deep.tool() == nothing()


def test_an_injected_message_during_the_recall_ends_it(deep):
    deep.reads, came = {("table", deep.memory.ids[1]): 5.0}, []

    def meanwhile():
        if not came:
            came.append(threading.Thread(target=lambda: deep.ask("<system-reminder>x</system-reminder>")))
            came[0].start(), came[0].join(5)
    deep.meanwhile = meanwhile
    deep.ask(MESSAGE), deep.settled()
    assert came and deep.asked() == [] and deep.tool() == nothing()


def test_another_session_s_message_goes_first(deep):
    """Between two requests the reading waits until no recall and no tool is at work."""
    deep.reads, order = {("table", deep.memory.ids[1]): 5.0}, []
    inside, leave = threading.Event(), threading.Event()

    def other():
        with deep.memory._access.recall("t:other"):
            inside.set()
            with deep.memory._access.waiting():
                leave.wait(10)
            order.append("other")

    def before_read(body):
        order.append("read")
        if order == ["read"]:
            threading.Thread(target=other).start()
            assert inside.wait(10)  # it is let in while a request is out: it waits for that one at the most
            threading.Timer(.2, leave.set).start()
    deep.before_read = before_read
    deep.ask(MESSAGE), deep.settled()
    assert order == ["read", "other", "read", "read"] and deep.tool()["count"] == 1


def test_it_begins_a_moment_after_the_last_message(deep, monkeypatch):
    """Messages that come one after another are all answered first: a request that is out would hold up the next one."""
    access, began = deep.memory._access, []
    monkeypatch.setattr(turn_recall, "STILL", 1.0)
    deep.reads, deep.before_read = {("table", deep.memory.ids[1]): 5.0}, lambda body: began.append(time.monotonic())
    deep.ask(MESSAGE)
    with access.recall("t:other"):
        pass
    answered = time.monotonic()
    assert not access.quiet(.01, still=5.0) and access.quiet(.01)
    with access.exclusive():
        pass  # a tool is waited for, but makes no new start
    deep.settled()
    assert began and .9 < began[0] - answered and deep.tool()["count"] == 1


def test_the_answer_and_a_tool_s_result_do_not_wait_for_it(deep):
    reading, go = threading.Event(), threading.Event()
    deep.reads, deep.before_read = {("table", deep.memory.ids[1]): 5.0}, lambda body: (reading.set(), go.wait(10))
    started = time.monotonic()
    deep.ask(MESSAGE)
    assert reading.wait(10) and deep.tool() == nothing() and time.monotonic() - started < 5
    go.set(), deep.settled()
    assert deep.tool()["count"] == 1  # with a later one
    deep.ask(MESSAGE.replace("table", "table now")), deep.settled()
    at_work, done = threading.Event(), threading.Event()

    def work():
        with deep.memory._access.exclusive():
            at_work.set(), done.wait(10)
    worker = threading.Thread(target=work)
    worker.start(), at_work.wait(10)
    started = time.monotonic()
    assert deep.tool() == nothing() and time.monotonic() - started < 1
    done.set(), worker.join(10)


def test_nothing_comes_back_that_was_taken_back_given_or_refused(deep, monkeypatch):
    umbrella, telescope, meeting = deep.memory.ids
    deep.reads = {("table", telescope): 5.0, ("table", umbrella): 2.0}
    monkeypatch.setattr(standalone, "doubted", lambda *a: {telescope})
    deep.ask(MESSAGE), deep.settled()
    assert deep.tool() == nothing()  # nor the next best in its place
    monkeypatch.setattr(standalone, "doubted", lambda *a: set())
    monkeypatch.setattr(said_before, "doubted", lambda *a: {telescope})
    deep.ask(MESSAGE), deep.settled()
    assert deep.tool() == nothing()
    monkeypatch.setattr(said_before, "doubted", lambda *a: set())
    deep.ask(MESSAGE), deep.settled()
    assert deep.tool()["fact_ids"] == [telescope]
    deep.ask(MESSAGE), deep.settled()
    assert deep.tool() == nothing()  # a turn ago
    recallable = deep.provider._recallable
    monkeypatch.setattr(deep.provider, "_recallable", lambda f: f["fact_id"] != telescope and recallable(f))
    deep.ask(MESSAGE), deep.settled()
    assert deep.tool()["fact_ids"] == [umbrella]  # one that recall never shows was no candidate


@pytest.mark.parametrize("way", ["search", "get", "recall"])
def test_a_fact_the_model_found_by_itself_meanwhile_is_not_handed_over(deep, way):
    umbrella, telescope, meeting = deep.memory.ids
    deep.reads = {("here.", telescope): -.5}
    assert deep.ask(MESSAGE)["fact_ids"] == []
    deep.settled()
    text = deep.provider.store.read("SELECT content FROM facts WHERE fact_id = ?", (telescope,))[0]["content"]
    if way == "recall":
        deep.facts = [{"fact_id": telescope, "cos": .9, "rank": 0, "strict": 9.0}]
        assert deep.ask(text, source="explicit")["fact_ids"] == [telescope]
    else:
        args = {"action": "search", "query": text} if way == "search" else {"action": "get", "fact_ids": [telescope]}
        assert text[:20] in str(deep.memory.call("fact_store", args, agent="t", session_id="s"))
    assert deep.tool() == nothing()


def test_a_near_miss_is_not_listed_under_the_message_and_may_still_be_handed_over(deep):
    umbrella, telescope, meeting = deep.memory.ids
    deep.facts = [{"fact_id": telescope, "cos": .9, "rank": 0, "strict": 9.0}]
    assert deep.ask("where does the telescope stand now")["fact_ids"] == [telescope]
    deep.facts = [{"fact_id": telescope, "cos": .9, "rank": 0, "strict": -.2}, {"fact_id": umbrella, "cos": .6, "rank": 1, "strict": -.9}]
    deep.reads = {("table", umbrella): 5.0}
    found = deep.ask(MESSAGE)
    deep.settled()
    assert found["count"] == 0 and found["context"] == found["block"] == "" and deep.asked()
    assert deep.tool()["fact_ids"] == [umbrella]  # the model has seen nothing of it


def test_a_fact_longer_than_the_user_lets_a_recall_take_is_not_handed_over(deep):
    telescope = deep.memory.ids[1]
    deep.facts, deep.reads = [{"fact_id": telescope, "cos": .9, "rank": 0, "strict": 9.0}], {("table", telescope): 5.0}
    deep.provider._max_tokens = 25
    assert deep.ask(MESSAGE)["count"] == 0 and deep.provider._budget_last["dropped"] == 1
    deep.settled()
    assert deep.tool() == nothing()
    deep.facts, deep.provider._max_tokens = [], 500
    deep.ask(MESSAGE), deep.settled()
    assert deep.tool()["fact_ids"] == [telescope]


def test_a_fact_that_changed_or_went_since_it_was_read_is_not_handed_over(deep):
    umbrella, telescope, meeting = deep.memory.ids
    deep.reads = {("table", telescope): 5.0, ("table", umbrella): 2.0}
    deep.ask(MESSAGE), deep.settled()
    deep.provider.store._write("UPDATE facts SET content = 'The telescope was sold.' WHERE fact_id = ?", (telescope,))
    assert deep.tool() == nothing()


def test_what_the_agent_does_and_the_deeper_look_bring_no_fact_twice(deep, monkeypatch):
    umbrella, telescope, meeting = deep.memory.ids
    deep.provider._retriever.names_fit = lambda text, f: True
    monkeypatch.setattr(acting, "BAR", {tuple(JUDGE.values()): 0.0})
    act = lambda n: deep.memory.while_acting(f"write_file: db/{n}.sql", agent="t", session_id="s", changes=True)
    deep.reads, deep.after = {("table", telescope): 5.0}, [{"fact_id": telescope, "cos": .5, "rank": 0, "strict": 5.0}]
    deep.ask(MESSAGE, before=""), deep.settled()
    assert act(1)["fact_ids"] == [telescope] and deep.tool() == nothing()
    deep.memory._sessions.repeats.clear(), deep.provider._injected.clear(), deep.memory._history.clear(), deep.memory._recalled.clear()
    deep.ask(MESSAGE, before=""), deep.settled()
    assert deep.tool()["fact_ids"] == [telescope] and act(2)["fact_ids"] == []


def test_a_tool_of_another_turn_or_session_leaves_it(deep):
    deep.reads = {("table", deep.memory.ids[1]): 5.0}
    deep.ask(MESSAGE, turn_id="t-1"), deep.settled()
    assert deep.tool(turn_id="sub-1") == nothing() and deep.tool(session="another") == nothing()
    assert deep.tool(turn_id="t-1")["count"] == 1


@pytest.mark.parametrize("says", [{"deeper": 0}, {"deeper": None}, {"device": "cpu"}, {"judge_adapter_sha256": "another"}, {"judge_adapter_sha256": None}])
def test_any_other_setup_is_as_it_was(deep, says):
    """An old sidecar says nothing of a deeper look; another adapter was not measured, nor a CPU."""
    deep.reads, deep.more = {("table", deep.memory.ids[1]): 5.0}, says
    deep.ask(MESSAGE), deep.settled()
    assert deep.asked() == [] and deep.tool() == nothing()


def test_what_fails_leaves_the_turn_as_it_is(deep):
    def failing(body):
        raise TimeoutError
    deep.reads, deep.before_read = {("table", deep.memory.ids[1]): 5.0}, failing
    found = deep.ask(MESSAGE)
    deep.settled()
    assert deep.tool() == nothing() and not found["degraded"] and deep.provider._judge_paused == deep.provider._judge_slow == 0.0
    deep.before_read, deep.fails = lambda body: None, TimeoutError()  # the judge itself: the message is told of that, and no more is asked of it
    deep.pairs.clear()
    assert deep.ask(MESSAGE)["degraded_reason"] == "timeout"
    deep.settled()
    assert deep.pairs == [] and deep.tool() == nothing()


def test_what_fails_before_the_reading_takes_nothing_from_the_recall(deep, monkeypatch):
    umbrella, telescope, asked = *deep.memory.ids[:2], []
    deep.facts = [{"fact_id": telescope, "cos": .9, "rank": 0, "strict": 9.0}]

    def busy(count):
        asked.append(count)
        raise sqlite3.OperationalError("database is locked")
    with monkeypatch.context() as m:
        m.setattr(wide_recall, "dense_budget", busy)
        found = deep.ask("where does the telescope stand now")
    assert asked and found["fact_ids"] == [telescope] and not found["degraded"] and deep.provider._judge_paused == 0.0

    class NoMore(threading.Thread):
        def start(self):
            raise RuntimeError("can't start new thread")
    deep.facts, deep.reads = [], {("table", umbrella): 5.0}
    with monkeypatch.context() as m:
        m.setattr(turn_recall.threading, "Thread", NoMore)
        assert not deep.ask(MESSAGE)["degraded"] and deep.memory.deeper._thread is None
        assert deep.tool() == nothing()
    deep.ask(MESSAGE), deep.settled()
    assert deep.tool()["fact_ids"] == [umbrella]  # the next one has its look


def test_a_reading_of_another_judge_counts_for_nothing(deep):
    deep.reads = {("table", deep.memory.ids[1]): 5.0}
    deep.before_read = lambda body: deep.more.update(judge_adapter_sha256="another")
    deep.ask(MESSAGE), deep.settled()
    assert deep.tool() == nothing()


def test_a_reading_past_its_time_is_given_up(deep, monkeypatch):
    deep.reads = {("table", deep.memory.ids[1]): 5.0}
    monkeypatch.setattr(deeper, "LASTS", -1.0)
    deep.ask(MESSAGE), deep.settled()
    assert deep.pairs == [] and deep.tool() == nothing()


def test_it_is_kept_for_so_many_sessions_and_ends_with_the_memory():
    read = turn_recall.Deeper(lambda look, going: [(look["n"], "")] if going() else [], lambda seconds, still: True)
    for n in range(read.SESSIONS + 3):
        read.begin(f"s{n}", read.opens(f"s{n}"), {"n": n})
    while read._thread:
        time.sleep(.005)
    assert len(read._held) == read.SESSIONS and read.take("s0") is None and read.take("s5") == ({"n": 5}, [(5, "")])
    read.expire(time.monotonic() + turn_recall.LASTS + 1)
    assert not read._held
    read.close(), read.begin("s", read.opens("s"), {"n": 1})
    assert not read._held and read._thread is None


def test_the_sidecar_makes_the_pool_and_reads_pairs(server, monkeypatch):  # noqa: F811
    facts = [{"fact_id": n, "content": f"Synthetic fact {n}.", "tags": "", "trust_score": .1 if n == 4 else .5} for n in range(6)]
    monkeypatch.setattr(server, "read_facts", lambda ids=None: [f for f in facts if ids is None or f["fact_id"] in ids])
    monkeypatch.setattr(server, "current_vector", lambda f: None if f["fact_id"] == 5 else np.eye(6, dtype=np.float32)[f["fact_id"]])
    monkeypatch.setattr(server, "_judge_whole", lambda texts, alike=None: [float(n) for n in range(len(texts))])
    close = {"the table": [.5, .4, .3, .2, .9, 0], "one": [0, .1, .9, .2, 0, 0], "two": [1, .2, .1, .3, 0, 0]}
    server.STATE.update(model=SimpleNamespace(encode=lambda texts, **_k: np.array([close[t] for t in texts], dtype=np.float32)),
                        device="cuda", judge=(None, None, 0, 0, "cuda"), judge_adapter_sha256="x", ready=True)
    ask = lambda body: post(server, body)
    body = {"query": "the table", "sentences": ["one", "two"], "ids": [5, 4, 9], "k": 3, "min_trust": .3}
    assert ask(body) == (200, {"pool": [[5, None], [0, 1], [1, 1], [2, 0]], "judge_profile": server.PROFILE, "judge_adapter_sha256": "x"})  # 4 is not trusted
    assert ask({**body, "sentences": []})[1]["pool"] == [[5, None], [0, None], [1, None], [2, None]]
    monkeypatch.setattr(server.deeper, "BEHIND", 1)  # the closest to the reply and the message that is not in the pool; 4 is closer and not trusted
    close["the reply\nthe table"] = [.9, .8, .1, .7, 1, 0]
    assert ask({**body, "k": 1, "behind": "the reply\nthe table"})[1]["pool"] == [[5, None], [0, 1], [1, 1]]
    assert ask({**body, "behind": "the reply\nthe table"})[1]["pool"] == [[5, None], [0, 1], [1, 1], [2, 0], [3, 1]]
    assert ask({**body, "behind": ""})[1]["pool"] == [[5, None], [0, 1], [1, 1], [2, 0]]
    status, out = ask({"read": [["a", [2, 9, 0]], ["b", [2, 4]]], "min_trust": .3})
    assert status == 200 and [(r["fact_id"], r["strict"]) for r in out["facts"]] == [(2, 0.0), (0, 1.0), (2, 2.0)]
    assert out["facts"][0]["mark"] == deeper.mark("Synthetic fact 2.", "") and out["judge_adapter_sha256"] == "x"
    assert ask({"read": [["a", list(range(40))]], "min_trust": .3})[0] == ask({"read": [], "min_trust": .3})[0] == ask({**body, "k": 99})[0] == 500
    server.STATE["device"] = "cpu"
    assert ask(body)[0] == 404


def post(server, body):  # noqa: F811
    from io import BytesIO
    out, data = {}, json.dumps(body).encode()
    server.Handler.do_POST(SimpleNamespace(headers={"Content-Length": str(len(data))}, rfile=BytesIO(data), path="/deeper",
                                           _send=lambda status, answer: out.update(status=status, answer=answer)))
    return out["status"], out["answer"]


def test_the_service_hands_it_over_with_a_tool_s_result(tmp_path, monkeypatch):
    service = Service(settings.load(tmp_path / "data", {}), "t")
    headers = {"X-Agent-Id": "zcode", "X-Agent-Instance": "i", "Authorization": "Bearer t"}
    ask = lambda **body: service.handle("POST", "/v1/updates", headers, json.dumps({"session_id": "s", **body}).encode())[1]
    given = lambda i: {**nothing(), "count": 1, "context": f"<memory-context>{i}</memory-context>", "fact_ids": [i]}
    monkeypatch.setattr(service.memory, "looked_deeper", lambda **k: given(7))
    monkeypatch.setattr(service.memory, "while_acting", lambda act, **k: given(8))
    told = ask()
    assert told["fact_ids"] == [7] and told["notice"].startswith("[Memory] A deeper look") and told["notice"].endswith("</memory-context>")
    assert ask(doing="write_file: a.sql")["fact_ids"] == [7, 8] and ask(subagent=True)["fact_ids"] == []
    monkeypatch.setattr(service.memory, "updates", lambda **k: {"notice": "changed", "fact_ids": [3]})
    monkeypatch.setattr(service.memory, "looked_deeper", lambda **k: 1 / 0)
    assert ask() == {"notice": "changed", "fact_ids": [3]}
    monkeypatch.setattr(service.memory, "looked_deeper", lambda **k: service.memory.provider.store.read("SELECT nothing"))
    assert ask() == {"notice": "changed", "fact_ids": [3]}  # nor does the word of what changed go with a store that fails it
    late = {**given(9), "stages": {"judge": "ran"}}
    monkeypatch.setattr(service.late, "look", lambda *a: late)
    monkeypatch.setattr(service.memory, "looked_deeper", lambda **k: given(7))
    assert ask()["fact_ids"] == [3, 9]  # a late recall comes alone
    monkeypatch.setattr(service.late, "look", lambda *a: None)
    service.config.values["recall"]["enabled"] = False
    assert ask()["fact_ids"] == [3]
    service.close()


def test_a_host_s_hook_says_that_a_tool_ran_in_a_subagent(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(client, "find", lambda data_dir: {"acts": True})
    monkeypatch.setattr(client, "call", lambda service, method, path, body=None, **k: sent.append(body) or (200, {"notice": ""}))
    event = {"hook_event_name": "PostToolUse", "session_id": "c-1", "tool_name": "Bash", "tool_input": {"command": "make"}}
    codex_hook.after_tool(event, tmp_path, "claude-code"), codex_hook.after_tool({**event, "agent_id": "a-1"}, tmp_path, "claude-code")
    assert ["subagent" in body for body in sent] == [False, True]
