"""A long-running service bounds the hot cache and restores a displaced session's current turn."""
import json

from conftest import add

from agents_memory_ledger import sessions
from agents_memory_ledger.core import Memory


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


def test_restart_recovers_turn_budget_and_repeats_without_saving_the_message(tmp_path):
    args = {"agent": "test-agent", "session_id": "private-session"}
    prompt = "Where is the red umbrella near the garden gate?"
    memory = Memory(tmp_path)
    try:
        fact = add(memory, "The red umbrella is beside the garden gate.")
        assert memory.recall(prompt, **args, turn_id="private-turn", source="person")["fact_ids"] == [fact]
        get = {"action": "get", "fact_ids": [fact] * 10}
        memory.call("fact_store", get, **args)
        rows = memory.provider.store.read("SELECT session, state FROM ledger_sessions")
        assert len(rows) == 1
        assert all(word not in str(tuple(rows[0])) for word in ("private", "test-agent", "umbrella", "gate"))
    finally:
        memory.close()

    memory = Memory(tmp_path)
    try:
        assert memory.recall(prompt, **args, source="person", turn_id="private-turn")["steered"]
        assert memory.call("fact_store", get, **args)["count"] == 0
        assert memory.recall(prompt, **args, source="person", turn_id="next")["fact_ids"] == []
        assert memory.call("fact_store", get, **args)["count"] == 1
        other = {**args, "agent": "other"}
        assert memory.recall(prompt, **other, source="person", turn_id="next")["fact_ids"] == [fact]
    finally:
        memory.close()


def test_restart_delivers_changes_once_to_the_right_turn(tmp_path):
    args = {"agent": "test", "session_id": "a"}
    memory = Memory(tmp_path)
    try:
        fact = add(memory, "The small kettle is on the first shelf.")
        memory.recall("Where is the small kettle?", **args, turn_id="foreground", source="person")
        memory.call("fact_store", {"action": "get", "fact_ids": [fact]}, **args)
        memory.provider.store.change_fact(fact, "The small kettle is on the last shelf.")
    finally:
        memory.close()
    for expected in (True, False):
        memory = Memory(tmp_path)
        try:
            assert not memory.updates(**args, turn_id="background")["notice"]
            assert ("last shelf" in memory.updates(**args, turn_id="foreground")["notice"]) == expected
        finally:
            memory.close()


def test_restored_repeats_expire_and_a_new_revision_is_visible(tmp_path):
    args = {"agent": "test", "session_id": "a", "source": "person"}
    query = "Where is the copper telescope?"
    for i, count in enumerate((1, 0, 1, 1)):
        memory = Memory(tmp_path, {"prefetch_repeat_turns": 1})
        try:
            if not i:
                fact = add(memory, "The copper telescope is in the cedar cabinet.")
            if i == 3:
                memory.provider.store.change_fact(fact, "The copper telescope is in the attic.")
            assert memory.recall(query, **args)["count"] == count
        finally:
            memory.close()


def test_invalid_checkpoint_cannot_inject_a_notice_or_break_recall():
    for state in ({"notices": [["unexpected", [1]]]}, {"opened": True}, {"history": [[True]]},
                  {"shown": {"1": "text"}}, {"documents": {"1": [3, "path"]}}, {"prior": "plain"},
                  {"repeats": {}}, {"repeats": [[1, "text", 2]]}, {"repeats": [None]}):
        assert sessions._checkpoint(json.dumps(state)) is None


def test_expired_and_anonymous_sessions_do_not_resume(tmp_path):
    args = {"agent": "a", "source": "person", "turn_id": "original"}
    memory = Memory(tmp_path)
    try:
        memory.recall("ok", session_id="", **args)
        memory.recall("ok", session_id="expired", **args)
        store = memory.provider.store
        assert len(store.read("SELECT session FROM ledger_sessions")) == 1
        with store._tx():
            store._write("UPDATE ledger_sessions SET touched = unixepoch('now', '-31 days')")
    finally:
        memory.close()
    memory = Memory(tmp_path)
    try:
        assert not memory.provider.store.read("SELECT session FROM ledger_sessions")
        assert not memory.recall("ok", session_id="expired", **args).get("steered")
    finally:
        memory.close()
