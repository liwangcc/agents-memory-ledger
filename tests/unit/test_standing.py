"""The standing memory: the few lines every agent has in every session, whatever the message is about. The user
writes it; a model may add a line the user stated, and a person is asked each time. Synthetic lines in a temporary
store."""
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

    assert "one line" in refused("Answer in Chinese.\nAnd keep it short.")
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
