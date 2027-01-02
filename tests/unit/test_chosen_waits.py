"""What becomes of a request to the 4B that has too little time, too little room, or others before it (engine/semantic/chosen.py):
without a model."""
import io
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from agents_memory_ledger import turn_recall
from agents_memory_ledger.core import nothing
from agents_memory_ledger.engine.semantic import chosen
from agents_memory_ledger.service import ANSWER, Service
from test_chosen import ADAPTER, JUDGE, LOOK, MESSAGE, gives, number, picks, reader, short  # noqa: F401  picks: the fixture
from test_said_before import REPLY, judged  # noqa: F401  the fixture
from test_sidecar_judge import server  # noqa: F401  the fixture


class OutOfMemoryError(RuntimeError):
    """As PyTorch calls it."""


@pytest.fixture
def sidecar(server, monkeypatch):  # noqa: F811
    """/judge of the 4B on 100 facts: ask(body) is what it answers; read, a function of the texts of one reading; log, what it noted;
    given, the texts of each reading."""
    facts = [{"fact_id": n, "content": f"Synthetic fact {n}.", "tags": f"keywords: Title {n}, word", "trust_score": .5} for n in range(1, 101)]
    held = SimpleNamespace(server=server, read=lambda texts: [float(number(t)) for t in texts], log=[], given=[], released=0)
    monkeypatch.setattr(server.chosen, "START", 3.4)
    monkeypatch.setattr(server.chosen, "_TURN", threading.Lock())
    monkeypatch.setattr(server, "read_facts", lambda ids=None: [f for f in facts if ids is None or f["fact_id"] in ids])
    monkeypatch.setattr(server, "current_vector", lambda f: np.array([1.0 - f["fact_id"] / 200], dtype=np.float32))
    monkeypatch.setattr(server, "log_failure", lambda what, e: held.log.append((what, type(e).__name__)))
    monkeypatch.setattr(server, "release", lambda: setattr(held, "released", held.released + 1))
    monkeypatch.setattr(server.chosen, "_fits", lambda hs, texts, docs: [-float(n) for n in range(len(docs))])
    held.one = reader()
    held.one.logits = lambda model, texts: held.given.append(texts) or np.array([[0.0, v] for v in held.read(texts)])
    server.STATE.update(model=SimpleNamespace(encode=lambda texts, **_k: np.ones((len(texts), 1), dtype=np.float32)), device="cuda", ready=True,
                        judge=(lambda texts, **_k: {"input_ids": texts}, SimpleNamespace(recall_projections=()), 1, 0, "cuda"), window=4,
                        judge_adapter_sha256=ADAPTER, picker=SimpleNamespace(rule=LOOK), one_pass=held.one)

    def ask(body=MESSAGE, **more):
        out, data = {}, json.dumps({"min_trust": .3, **body, **more}).encode()
        server.Handler.do_POST(SimpleNamespace(headers={"Content-Length": str(len(data))}, rfile=io.BytesIO(data), path="/judge",
                                               _send=lambda status, answer: out.update(answer, status=status)))
        return out

    held.ask = ask
    return held


@pytest.mark.parametrize("error", [OutOfMemoryError("made up"), RuntimeError("CUDA error: out of memory")])
def test_a_look_that_finds_no_room_on_the_card_is_left_out_of_that_message_alone(sidecar, error):
    """The eight that hs has first are read, one_pass.py stays, and the next message has its look."""
    whole = sidecar.read

    def once(texts):
        sidecar.read = whole
        raise error

    before = sidecar.ask()
    assert [len(some) for some in sidecar.given] == [60, 8] and [r["fact_id"] for r in before["chosen"]] == [*range(60, 52, -1)]
    sidecar.given.clear()
    sidecar.read = once
    out = sidecar.ask()
    assert [r["fact_id"] for r in out["chosen"]] == [*range(1, 9)] and [len(some) for some in sidecar.given] == [60, 8]
    assert sidecar.released == 1 and sidecar.log == [("no room on the card for a reading", type(error).__name__)]
    assert sidecar.ask() == {**before, "ms": pytest.approx(0, abs=10000), "waited": pytest.approx(0, abs=1)}
    assert sidecar.server.STATE["one_pass"] is sidecar.one and not sidecar.one.held


def test_a_message_that_finds_no_room_at_all_is_not_read_and_the_next_one_is(sidecar, monkeypatch):
    def full(*_, **_k):
        raise OutOfMemoryError("made up")

    read, sidecar.read = sidecar.read, full
    assert sidecar.ask()["busy"] is True and sidecar.ask()["status"] == 200 and sidecar.released == 4  # a look and the eight, twice
    sidecar.read = read
    assert sidecar.ask()["chosen"] and sidecar.server.STATE["one_pass"] is sidecar.one
    fits = sidecar.server.chosen._fits
    monkeypatch.setattr(sidecar.server.chosen, "_fits", full)
    assert sidecar.ask()["busy"] is True  # nor for hs
    monkeypatch.setattr(sidecar.server.chosen, "_fits", fits)
    encode, sidecar.server.STATE["model"].encode = sidecar.server.STATE["model"].encode, full
    assert sidecar.ask() == {"busy": True, "status": 200}  # nor for BGE
    sidecar.server.STATE["model"].encode = encode
    assert sidecar.ask()["chosen"]


def test_another_error_is_one_and_the_2b_goes_on_in_batches(sidecar, monkeypatch):
    def broken(*_):
        raise RuntimeError("something else")

    sidecar.read = broken
    assert sidecar.ask()["status"] == 500 and sidecar.server.STATE["one_pass"] is sidecar.one
    monkeypatch.setattr(sidecar.server, "_last_logits", lambda model, enc, dev, window: np.zeros((len(enc["input_ids"]), 2)))
    sidecar.server.STATE["picker"] = None
    assert sidecar.ask({"query": "cut", "ids": [9], "k": 3})["status"] == 200 and sidecar.server.STATE["one_pass"] is None


def test_the_sidecar_reads_for_one_at_a_time_and_for_nobody_who_has_gone(sidecar):
    """"left": how long the service waits. It says how long others took first, and stops where nobody waits any more."""
    reads, goes, found = threading.Event(), threading.Event(), {}
    whole = sidecar.read

    def slow(texts):
        reads.set()
        goes.wait(5)
        return whole(texts)

    sidecar.read = slow
    first = threading.Thread(target=lambda: found.update(sidecar.ask(left=9)))
    first.start()
    assert reads.wait(5)
    came = time.monotonic()
    assert sidecar.ask(left=.7) == {"busy": True, "status": 200} and .1 < time.monotonic() - came < .6  # before the service gives up
    assert sidecar.ask(left=.2)["busy"] is True
    sidecar.read = whole
    threading.Timer(.3, goes.set).start()
    second = sidecar.ask(left=9)
    first.join(5)
    assert found["chosen"] and found["waited"] < .1 and second["chosen"] == found["chosen"] and .1 < second["waited"] < 2

    def long(texts):
        time.sleep(.3)
        return whole(texts)

    sidecar.read = long
    sidecar.given.clear()
    assert sidecar.ask(left=.7)["busy"] is True and [len(some) for some in sidecar.given] == [60]  # the eight would come too late
    assert sidecar.ask(left=2)["chosen"] and sidecar.ask()["chosen"] and not sidecar.server.chosen._TURN.locked()
    sidecar.read = lambda texts: 1 / 0
    assert sidecar.ask()["status"] == 500 and not sidecar.server.chosen._TURN.locked()


def test_the_judge_is_forgotten_whole_when_it_does_not_load(server, monkeypatch):  # noqa: F811
    """And with the public hs-rerank-1 the log says which one it needs."""
    pytest.importorskip("torch")
    import sys

    logged, hs = [], SimpleNamespace(weights="0" * 64)
    monkeypatch.setitem(sys.modules, "wide_judge", SimpleNamespace(CrossEncoder=lambda directory, device, taught: hs))
    monkeypatch.setitem(sys.modules, "instinct", SimpleNamespace(HostLookup=lambda layer: layer, BATCH={chosen.PROFILE: 4}, PACKED=ADAPTER, SCALE={},
                                                                 judge=lambda *a: 1 / 0))
    monkeypatch.setattr(server, "log_failure", lambda what, e: logged.append(what))
    for name, value in dict(JUDGE="x", DEVICE="cuda", PROFILE=chosen.PROFILE).items():
        monkeypatch.setattr(server, name, value)
    monkeypatch.setenv("SEMANTIC_WIDE_HS", "x")
    server.load_judge()
    assert server.STATE["judge"] is server.STATE["picker"] is None and "public hs-rerank-1" in logged.pop()
    hs.weights, hs.model = chosen.TAUGHT["model.safetensors"], SimpleNamespace(model=SimpleNamespace(embeddings=SimpleNamespace(tok_embeddings=None)))
    monkeypatch.setattr(server.chosen, "_fits", lambda *a: [0.0])
    server.load_judge()  # hs is there, and the 4B fails
    assert server.STATE["judge"] is server.STATE["picker"] is None and logged == ["judge unavailable"]


def test_a_sidecar_that_was_busy_leaves_nobody_waiting_but_the_message(picks):
    """It is looked up again after a tool; others, and the acts of the turn, go on."""
    umbrella, telescope, _ = picks.memory.ids
    act = lambda name: picks.memory.while_acting(name, agent="t", session_id="s", changes=True)  # noqa: E731
    provider = picks.provider
    picks.more = {"busy": True}
    found = picks.ask("where does the second one stand")
    assert (found["degraded_reason"], found["fact_ids"]) == ("timeout", []) and found["degraded_reason"] in turn_recall.WAITS
    assert provider._judge_paused == provider._judge_slow == 0.0 and picks.asked_for()[-1]["left"] == 5.0
    assert act("write_file: one")["fact_ids"] == [] and provider._no_act == 0.0
    picks.more = gives(umbrella)
    assert picks.memory.recall("where is the first one", agent="t", session_id="another", source="person")["fact_ids"] == [umbrella]
    assert picks.ask("where does the second one stand", late=True)["fact_ids"] == [umbrella]
    picks.more = gives(telescope, waited=4.5)
    assert picks.ask("where does the third one stand")["fact_ids"] == [telescope] and provider._judge_slow == 0.0


def test_a_wait_behind_others_is_not_the_judge_s_fault(picks, monkeypatch):
    """Where the service gave up first. With nobody before it, it is, as ever."""
    provider, other, reads, goes = picks.provider, picks.provider.transport, threading.Event(), threading.Event()
    picks.more = gives()

    def transport(route, body, timeout):
        if route == "/judge" and "first" in body["message"]:
            reads.set()
            goes.wait(5)
        elif route == "/judge":
            raise TimeoutError
        return other(route, body, timeout)

    monkeypatch.setattr(provider, "transport", transport)
    first = threading.Thread(target=lambda: picks.memory.recall("where is the first one", agent="t", session_id="another", source="person"))
    first.start()
    assert reads.wait(5)
    assert picks.ask("where does the second one stand")["degraded_reason"] == "timeout"
    assert provider._judge_paused == provider._judge_slow == 0.0
    goes.set()
    first.join(5)
    assert picks.ask("where does the third one stand")["degraded_reason"] == "timeout"
    assert provider._judge_paused > time.monotonic() + 10 and provider._judge_slow > time.monotonic() + 10 and chosen._reading == [0]


def test_the_2b_is_asked_as_ever_and_waited_for_as_long(judged, monkeypatch):  # noqa: F811
    waits, other = [], judged.provider.transport
    monkeypatch.setattr(judged.provider, "transport", lambda route, body, timeout: waits.append((route, timeout)) or other(route, body, timeout))
    judged.ask("where does the second one stand", until=time.monotonic() + .01)
    assert dict(waits)["/judge"] == max(1.5, judged.provider._sem_timeout) and not any("left" in (body or {}) for _, body in judged.sent)
    judged.more = {"facts": [{"fact_id": judged.memory.ids[0], "cos": .9, "rank": 0, "strict": 9.0}]}
    assert judged.ask("where is the red umbrella", until=time.monotonic() - 1)["fact_ids"] == judged.memory.ids[:1]
    judged.fails = TimeoutError()
    judged.ask("where does the third one stand")
    assert judged.provider._judge_paused > time.monotonic()


def test_what_comes_when_the_client_has_gone_was_not_given(picks, monkeypatch):
    """The time that it allows is for the index, the message, and the step of the agent together."""
    umbrella, telescope, _ = picks.memory.ids
    waits, now, ask = [], [100.0], picks.provider.transport
    spend = {"/sync": 2.0, "/judge": 1.0}

    def transport(route, body, timeout):
        waits.append((route, round(timeout, 1)))
        now[0] += spend.get(route, 0)
        return ask(route, body, timeout)

    for name in ("core", "engine.semantic", "engine.semantic.chosen", "engine.semantic.acting"):
        monkeypatch.setattr(f"agents_memory_ledger.{name}.time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(picks.provider, "transport", transport), monkeypatch.setattr(picks.memory, "_ask", transport)
    picks.provider._sem_timeout, picks.more = 3.0, gives(umbrella)
    assert picks.ask("where does the second one stand", until=104.0)["fact_ids"] == [umbrella]
    assert [w for w in waits if w[0] != "/health"] == [("/sync", 3.0), ("/judge", 2.0)]
    picks.more, now[0], spend["/judge"] = gives(telescope), 200.0, 2.5  # it answers, and what is left is over
    late = picks.ask("where does the third one stand", until=204.0)
    assert (late["fact_ids"], late["degraded_reason"], late["stages"]["judge"]) == ([], "timeout", "failed")
    window = [fact for fact, *_ in picks.memory._sessions.repeats["t:s"]]
    assert window == [umbrella] and picks.memory._history["t:s"][-1] == []
    spend.update({"/sync": 5.0})
    assert picks.ask("where does the fourth one stand", until=now[0] + 4)["degraded_reason"] == "timeout" and waits[-1][0] == "/sync"  # not asked
    assert picks.provider._judge_paused == 0.0
    spend.update({"/sync": 0.0, "/judge": 1.0})
    assert picks.ask("where does the third one stand", until=now[0] + 4, late=True)["fact_ids"] == [telescope]


def test_an_act_that_comes_too_late_was_not_given_either(picks, monkeypatch):
    umbrella, telescope, _ = picks.memory.ids
    picks.more = gives()
    picks.ask("add that table too, please")
    now, ask, waits = [100.0], picks.provider.transport, []

    def transport(route, body, timeout):
        waits.append(round(timeout, 1))
        now[0] += 1.5
        return ask(route, body, timeout)

    for name in ("core", "engine.semantic", "engine.semantic.chosen", "engine.semantic.acting"):
        monkeypatch.setattr(f"agents_memory_ledger.{name}.time", SimpleNamespace(monotonic=lambda: now[0]))
    picks.provider._judge_health_until = 1e9
    monkeypatch.setattr(picks.provider, "transport", transport)
    act = lambda name, **k: picks.memory.while_acting(name, agent="t", session_id="s", changes=True, **k)["fact_ids"]  # noqa: E731
    picks.more = gives(telescope)
    assert act("write_file: one", until=101.0) == [] and waits == [1.0] and not picks.memory._sessions.repeats["t:s"]
    assert act("write_file: two", until=now[0] + 9) == [telescope] and waits[-1] == 3.0


def test_the_service_keeps_to_what_its_client_says_it_allows(picks, monkeypatch):
    """A late recall is made within the time of the tool that brings it, and stays held where that was too short."""
    service, seen = Service.__new__(Service), []
    service.memory, service.late, service.semantic = picks.memory, turn_recall.Late(), {"state": "ready"}
    service.config = SimpleNamespace(values={"recall": {"enabled": True}})
    now = time.monotonic()
    assert service._until({"within": 7}) - now == pytest.approx(7 - ANSWER, abs=.5) and ANSWER < .5
    assert [service._until(data) for data in ({}, {"within": None}, {"within": "7"}, {"within": 0}, {"within": True}, {"within": 99})] == [None] * 6

    def recall(prompt, **k):
        seen.append((prompt, k["before"], k["until"] and k["until"] - time.monotonic()))
        return {**nothing(), "degraded": seen[1:] == [], "degraded_reason": "timeout" if seen[1:] == [] else ""}

    monkeypatch.setattr(picks.memory, "recall", recall)
    service.late.hold(("t", "s"), ["the second one", REPLY, {}])
    tool = lambda **data: service._updates({"agent": "t", "data": {"session_id": "s", **data}})  # noqa: E731
    tool(within=5)
    tool()
    assert [(prompt, before) for prompt, before, _ in seen] == [("the second one", REPLY), ("the second one", "")]  # then without the reply
    assert seen[0][2] == pytest.approx(5 - ANSWER, abs=.5) and seen[1][2] is None


def test_the_best_bar_is_for_the_best_of_what_may_be_shown(picks, monkeypatch):
    """A fact that recall refuses takes no place, neither for a message nor for an act. One that was given before keeps its own."""
    umbrella, telescope, meeting = picks.memory.ids
    allowed = picks.provider._recallable
    monkeypatch.setattr(picks.provider, "_recallable", lambda f: f["fact_id"] != umbrella and allowed(f))
    picks.more = {"chosen": [{"fact_id": umbrella, "strict": 4.0}, {"fact_id": telescope, "strict": 1.5}, {"fact_id": meeting, "strict": 1.4}], "bars": [1.0, 2.5]}
    assert picks.ask("where does the second one stand")["fact_ids"] == [telescope]
    assert picks.ask("where does the third one stand")["fact_ids"] == []  # 1.4 is still not the best
    picks.more = gives()
    picks.memory.recall("add that table too", agent="t", session_id="b", source="person")
    picks.more = {"chosen": [{"fact_id": umbrella, "strict": 4.0}, {"fact_id": meeting, "strict": 1.5}], "bars": [1.0, 2.5]}
    assert picks.memory.while_acting("write_file: one", agent="t", session_id="b", changes=True)["fact_ids"] == [meeting]


@pytest.mark.parametrize("given, kept, held", [(True, True, True), (True, False, False), (False, True, False)])
def test_a_turn_whose_session_was_summed_up_has_the_fact_it_was_given(picks, monkeypatch, given, kept, held):
    """Where that came again, and not for what only an older turn had."""
    umbrella, telescope, _ = picks.memory.ids
    picks.more = gives(telescope)
    picks.ask("where does the first one stand")
    picks.more = gives(umbrella) if given else gives()
    picks.ask("and where does the other one stand")
    if not kept:
        monkeypatch.setattr(picks.provider, "given_again", lambda ids, **k: "")
    picks.memory.compacted(agent="t", session_id="s")
    picks.more = gives()
    act = lambda name: picks.memory.while_acting(name, agent="t", session_id="s", changes=True) and picks.asked_for()[-1]["held"]  # noqa: E731
    assert act("write_file: one") is held
    picks.memory.compacted(agent="t", session_id="s")  # and again in the same turn
    assert act("write_file: two") is held
    picks.ask("and the third, please")
    assert act("write_file: three") is False


def test_the_hook_says_how_long_it_waits(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(turn_recall.client, "ensure", lambda data_dir, wait: {"url": "x"})
    monkeypatch.setattr(turn_recall.client, "call", lambda service, method, path, body, agent, timeout: sent.append((body, timeout)) or (200, {"ok": 1}))
    turn_recall.ask(tmp_path, {"prompt": "x", "session_id": "s", "source": "unverified"}, "codex", 7.0)
    (body, timeout), = sent
    assert body["within"] == timeout == pytest.approx(7.0, abs=.2) and body["wait"] == pytest.approx(5.0, abs=.2)
