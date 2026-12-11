"""A long-running service bounds the hot cache and restores a displaced session's current turn."""
from agents_memory_ledger import sessions


def test_the_session_heard_from_least_recently_goes_first():
    recent = sessions.Recent(limit=2)
    assert recent.touch("a") is None and recent.touch("b") is None
    assert recent.touch("a") is None  # heard from again: now the newest
    assert recent.touch("c") == "b" and recent.touch("d") == "a"


def test_a_displaced_session_recovers_its_current_turn_and_read_budget(memory):
    memory._recent.limit = 2
    umbrella = memory.ids[0]

    def message(session):
        memory.recall("Where is the red umbrella?", agent="codex", session_id=session, source="person",
                      turn_id=f"{session}-1")
        memory.call("fact_store", {"action": "get", "fact_ids": [umbrella]}, agent="codex", session_id=session)

    message("a")
    message("b")
    kept = [memory._read, memory._shown, memory._recalled, memory._history, memory._turns]
    assert all("codex:a" in held and "codex:b" in held for held in kept), kept
    message("c")
    assert not any("codex:a" in held for held in kept) and all("codex:c" in held for held in kept)
    # The latest turn and its read budget survive displacement while a host still uses that turn.
    assert memory.recall("Where is the red umbrella?", agent="codex", session_id="a", source="person",
                         turn_id="a-1")["steered"]
    assert memory._read["codex:a"] == 1
    assert umbrella in memory._shown["codex:a"]
