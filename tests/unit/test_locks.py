"""Independent sessions can overlap network waits. A tool still needs the engine to itself."""
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest


def test_an_after_tool_check_does_not_wait_for_another_sessions_recall(memory, monkeypatch):
    asked, answer = threading.Event(), threading.Event()

    def sidecar(route, body, timeout):  # a sidecar that answers when the test says so
        asked.set()
        answer.wait(10)
        return {"candidates": []}

    monkeypatch.setattr(memory.provider, "_sem_enabled", True)
    monkeypatch.setattr(memory.provider, "transport", sidecar)
    memory.reminders_enabled = False  # no background embedding worker may outlive the simulated sidecar
    recall = threading.Thread(target=memory.recall, args=("Where is the red umbrella beside the garden gate?",),
                              kwargs={"agent": "codex", "session_id": "busy", "source": "person"})
    recall.start()
    try:
        assert asked.wait(10)  # the recall waits on the sidecar now
        checked, read = threading.Event(), threading.Event()
        threading.Thread(target=lambda: (memory.updates(agent="zcode", session_id="other"), checked.set()),
                         daemon=True).start()
        assert checked.wait(5)  # the other session's check did not wait for it
        get = {"action": "get", "fact_ids": [memory.ids[0]]}
        threading.Thread(target=lambda: (memory.call("fact_store", get, agent="zcode", session_id="other"),
                                         read.set()), daemon=True).start()
        assert not read.wait(0.5)  # a read through the engine waits its turn
    finally:
        answer.set()
        recall.join(10)
    assert read.wait(5) and not recall.is_alive()


def test_overlapping_recalls_keep_separate_diagnostics_and_session_budgets(memory, monkeypatch):
    entered, resume = threading.Event(), threading.Event()
    one = "Where is the red umbrella beside the garden gate?"
    two = "Where is the copper telescope in the cedar cabinet?"

    def sidecar(route, body, timeout):
        if route == "/candidates" and body["query"] == one:
            entered.set()
            assert resume.wait(10)
            raise TimeoutError("simulated delay")
        return {"candidates": []}

    monkeypatch.setattr(memory.provider, "_sem_enabled", True)
    monkeypatch.setattr(memory.provider, "transport", sidecar)
    memory.reminders_enabled = False
    for agent in ("codex", "zcode"):
        memory.recall("ok", agent=agent, session_id="chat", source="person")
    with ThreadPoolExecutor(3) as workers:
        first = workers.submit(memory.recall, one, agent="codex", session_id="chat", source="explicit")
        try:
            assert entered.wait(10)
            second = workers.submit(memory.recall, two, agent="zcode", session_id="chat", source="explicit")
            assert second.result(5)["fact_ids"] == [memory.ids[1]]
            read = workers.submit(memory.call, "fact_store", {"action": "get", "fact_ids": memory.ids},
                                  agent="zcode", session_id="chat")
            assert memory.updates(agent="zcode", session_id="chat")["notice"] == ""
        finally:
            resume.set()
        a, b = first.result(10), second.result(10)
        assert a["degraded_reason"] == "timeout" and a["stages"]["semantic"] == "failed"
        assert not b["degraded"] and b["stages"]["semantic"] == "ran"
        assert read.result(10)["count"] == 3
    assert memory._read["codex:chat"] == 0 and memory._read["zcode:chat"] == 3


@pytest.mark.parametrize("pause", ["/health", "/sync", "/judge"])
def test_judge_wait_allows_other_sessions_but_never_the_same_session(memory, monkeypatch, pause):
    entered, resume, duplicate = threading.Event(), threading.Event(), threading.Event()
    one = "Where is the red umbrella beside the garden gate?"
    two = "Where is the copper telescope in the cedar cabinet?"

    def sidecar(route, body, timeout):
        if route == pause and not entered.is_set():
            entered.set()
            assert resume.wait(10)
        if route == "/health":
            return {"ok": True, "judge": True}
        if route == "/sync":
            return {"remaining": 0}
        if route == "/judge":
            return {"facts": [{"fact_id": i, "strict": 6.0, "cos": 0.9} for i in body["ids"]]}
        raise AssertionError(route)

    monkeypatch.setattr(memory.provider, "_sem_enabled", True)
    monkeypatch.setattr(memory.provider, "_judge", True)
    monkeypatch.setattr(memory.provider, "transport", sidecar)
    monkeypatch.setattr(memory, "_ask", sidecar)
    memory.reminders_enabled = False

    def recall(query, session, again=False):
        if again:
            duplicate.set()
        return memory.recall(query, agent="a", session_id=session, turn_id="same", source="person")

    with ThreadPoolExecutor(3) as pool:
        first = pool.submit(recall, one, "one")
        try:
            assert entered.wait(5)
            same = pool.submit(recall, one, "one", True)
            assert duplicate.wait(5)
            other = pool.submit(recall, two, "two").result(5)
            assert other["fact_ids"] == [memory.ids[1]] and other["stages"]["judge"] == "ran"
            assert not same.done()
        finally:
            resume.set()
        result = first.result(5)
        assert result["fact_ids"] == [memory.ids[0]] and not result["degraded"]
        assert same.result(5)["steered"]


def test_waiting_recall_keeps_its_window_when_other_sessions_fill_the_cache(memory, monkeypatch):
    entered, resume = threading.Event(), threading.Event()
    one = "Where is the red umbrella beside the garden gate?"
    two = "Where is the copper telescope in the cedar cabinet?"

    def sidecar(route, body, timeout):
        if body["query"] == one and not entered.is_set():
            entered.set()
            assert resume.wait(10)
        return {"candidates": []}

    monkeypatch.setattr(memory._engine.base, "_MAX_TRACKED_SESSIONS", 1)
    monkeypatch.setattr(memory.provider, "_sem_enabled", True)
    monkeypatch.setattr(memory.provider, "transport", sidecar)
    memory.reminders_enabled = False
    memory._recent.limit = 1
    args = {"agent": "a", "session_id": "one", "source": "person"}
    with ThreadPoolExecutor(2) as workers:
        pending = workers.submit(memory.recall, one, **args)
        try:
            assert entered.wait(5)
            other = workers.submit(memory.recall, two, agent="a", session_id="two", source="person")
            assert other.result(5)["fact_ids"] == [memory.ids[1]]
        finally:
            resume.set()
        assert pending.result(5)["fact_ids"] == [memory.ids[0]]
    assert memory.recall(one, **args)["fact_ids"] == []
    assert memory.recall(two, agent="a", session_id="two", source="person")["fact_ids"] == []
    assert len(memory.provider._injected) == 1
