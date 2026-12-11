"""A recall waiting on the sidecar holds the engine, not the rest of the memory: another session's after-tool check
goes on meanwhile; what enters the engine waits its turn. Synthetic facts in a temporary store."""
import threading


def test_an_after_tool_check_does_not_wait_for_another_sessions_recall(memory, monkeypatch):
    asked, answer = threading.Event(), threading.Event()

    def sidecar(route, body, timeout):  # a sidecar that answers when the test says so
        asked.set()
        answer.wait(10)
        return {"candidates": []}

    monkeypatch.setattr(memory.provider, "_sem_enabled", True)
    monkeypatch.setattr(memory.provider, "transport", sidecar)
    monkeypatch.setattr(memory, "_ask", lambda route, body, timeout: {})  # the reminder's own asks: nothing to say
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
    from concurrent.futures import ThreadPoolExecutor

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
    for agent in ("codex", "zcode"):
        memory.recall("ok", agent=agent, session_id="chat", source="person")
    with ThreadPoolExecutor(3) as workers:
        first = workers.submit(memory.recall, one, agent="codex", session_id="chat", source="explicit")
        try:
            assert entered.wait(10)
            second = workers.submit(memory.recall, two, agent="zcode", session_id="chat", source="explicit")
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
