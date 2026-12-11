"""A long-running service keeps word of its most recent sessions only: the oldest is forgotten, with all that was kept
of it, when another comes. Synthetic facts in a temporary store."""
from agents_memory_ledger import sessions


def test_the_session_heard_from_least_recently_goes_first():
    recent = sessions.Recent(limit=2)
    assert recent.touch("a") is None and recent.touch("b") is None
    assert recent.touch("a") is None  # heard from again: now the newest
    assert recent.touch("c") == "b" and recent.touch("d") == "a"


def test_a_memory_forgets_all_it_kept_of_a_session_it_has_not_heard_from_for_longest(memory):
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
    # heard from again, it starts over as a new session would: its turn is a new one, recalled for
    assert not memory.recall("Where is the red umbrella?", agent="codex", session_id="a", source="person",
                             turn_id="a-1").get("steered")
