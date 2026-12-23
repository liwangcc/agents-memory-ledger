"""The standing memory: the few lines every agent has in every session, whatever the message is about. The user
writes it; a model may add a line the user stated, and a person is asked each time. Synthetic lines in a temporary
store."""
import sqlite3

import pytest

from agents_memory_ledger import standing

ENGLISH = "Write commit messages in English."
UMBRELLA = "Where is the red umbrella beside the garden gate?"
HEAD = "[Standing memory: what the user set for every session."


def said(memory, prompt=UMBRELLA, session="s", source="person"):
    return memory.recall(prompt, agent="codex", session_id=session, source=source)["context"]


def test_a_model_adds_a_line_the_user_stated_and_a_person_is_asked(memory):
    line = {"action": "standing", "content": ENGLISH}
    assert memory.call("fact_store", line, agent="codex")["code"] == "approval_required"  # never unasked
    directive = memory.preview("fact_store", line, agent="codex")
    assert directive["action"] == "approve" and ENGLISH in directive["message"]
    assert "every agent" in directive["message"].lower() and "every session" in directive["message"]
    added = memory.call("fact_store", line, directive, agent="codex")
    assert added["status"] == "standing_added" and added["standing"]["text"] == ENGLISH
    assert (memory.data_dir / "standing.md").read_text(encoding="utf-8") == ENGLISH + "\n"
    again = memory.call("fact_store", line, memory.preview("fact_store", line))  # there already: nothing twice
    assert again["status"] == "standing_exists" and memory.standing()["text"] == ENGLISH
    assert memory.provider.store.read("SELECT COUNT(*) FROM facts")[0][0] == 3  # a line, not a fact

    def refused(content):
        out = memory.call("fact_store", {"action": "standing", "content": content})
        assert out["code"] == "invalid", out
        return out["error"]

    for separator in ("\n", "\r", "\r\n", "\u0085", "\u2028", "\u2029"):
        assert "one line" in refused(f"Answer in Chinese.{separator}And keep it short.")
    assert "one line" in refused("x" * (standing.LINE + 1)) and "one line" in refused("  ")
    assert "credential" in refused("Deploy with DEPLOY_TOKEN=9f8e7d6c5b4a3f2e1d0c every time.")
    memory.standing("\n".join(f"Rule number {n:02d}: " + "w" * 88 for n in range(13)))  # 1364 of 1375 characters
    full = refused("Answer in Chinese.")  # full: only the user makes room, and the model is told what is there
    assert "is full" in full and "settings page" in full and "Rule number 03" not in full
    store = next(tool for tool in memory.tool_schemas() if tool["name"] == "fact_store")
    assert "standing" in store["parameters"]["properties"]["action"]["enum"]
    help_text = memory.call("fact_store", {"action": "help", "query": "standing"})["help"]
    assert "standing {content}" in help_text and "with the user's approval" in help_text


def test_every_session_is_shown_it_once_and_again_when_it_changed(memory, monkeypatch):
    """With the first message of a session, whatever it is about; not with each message; again when the user changed
    it, and after a long while (a long session's context is summarised). A read is no message. Hermes takes it into
    its system prompt."""
    assert HEAD not in said(memory)  # nothing set: nothing shown
    memory.standing(f"- {ENGLISH}\n\n* Answer in Chinese.\n")  # as a person types it: bullets and blank lines
    assert memory.standing() == {"text": f"{ENGLISH}\nAnswer in Chinese.", "used": len(ENGLISH) + 19, "limit": standing.LIMIT,
                                 "file": str(memory.data_dir / "standing.md")}
    first = said(memory, session="a")
    assert first.startswith(HEAD) and f"- {ENGLISH}\n- Answer in Chinese." in first
    assert first.index(HEAD) < first.index("<memory-context>")  # before the recalled facts, outside their fence
    assert HEAD not in said(memory, "Where is the copper telescope kept?", session="a")  # once a session
    assert HEAD in said(memory, session="b") and HEAD not in said(memory, session="c", source="explicit")
    memory.standing(ENGLISH)  # the user took a line out on the settings page
    changed = said(memory, "What time is the Friday meeting?", session="a")
    assert HEAD in changed and "Answer in Chinese" not in changed
    monkeypatch.setattr(standing, "REFRESH", 3)
    shown = [HEAD in said(memory, f"Question {n} about the garden gate?", session="a") for n in range(5)]
    assert shown == [False, False, True, False, False]  # again after a while, then not
    assert memory.system_prompt().startswith(HEAD) and ENGLISH in memory.system_prompt()
    with pytest.raises(ValueError, match=str(standing.LIMIT)):
        memory.standing("x" * (standing.LIMIT + 1))
    assert memory.standing()["text"] == ENGLISH  # too long: nothing was written


def test_a_session_is_told_when_lines_it_was_shown_no_longer_hold(memory):
    """What a session was shown stays in its context: a line the user took out must not go on being followed."""
    memory.standing(f"{ENGLISH}\nAnswer in Chinese.")
    said(memory, session="a")
    memory.standing(ENGLISH)
    assert "replace any shown earlier" in said(memory, session="a")
    memory.standing("")
    assert said(memory, session="a").startswith(standing._CLEARED)
    assert standing._CLEARED not in said(memory, session="a")  # once
    assert standing._CLEARED not in said(memory, session="b")  # it was shown nothing to take back
    memory.standing(ENGLISH)
    assert HEAD in said(memory, session="a") and HEAD in said(memory, session="b")


def test_standing_display_does_not_expire_fact_caches(memory):
    memory.standing(ENGLISH)
    store = memory.provider.store
    said(memory)
    passes = memory.files()["passes"]
    index = memory.provider._two_hop_index()
    for session in ("s", "t", "s"):
        said(memory, session=session)
        assert memory.provider._two_hop_index() is index
    assert memory.files()["passes"] == passes

    # Real changes made on this connection or elsewhere must still invalidate both caches.
    fact = memory.ids[0]
    for external in (False, True):
        query = "UPDATE facts SET tags = ? WHERE fact_id = ?"
        values = (f"synthetic-{external}", fact)
        if external:
            with sqlite3.connect(store.db_path) as conn:
                conn.execute(query, values)
        else:
            with store._tx():
                store._write(query, values)
        said(memory)
        assert memory.files()["passes"] > passes
        assert memory.provider._two_hop_index() is not index
        passes, index = memory.files()["passes"], memory.provider._two_hop_index()
