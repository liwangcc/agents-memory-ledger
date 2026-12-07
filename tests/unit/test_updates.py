"""Word of changed facts in the middle of a turn: the facts recalled for a session's latest message, and what became
of them after another session changed them; and input steered into a running turn, which recalls nothing.
Synthetic facts in a temporary store."""
from agents_memory_ledger.core import nothing
from conftest import versions

UMBRELLA = "Where is the red umbrella beside the garden gate?"
MEETING = "周五的例会改到几点？"


def current(memory, fact):
    """The fact's revision now."""
    return memory._versions([fact])[fact]


def write(memory, agent, **args):
    """A write as an agent's session "s" asks for it, having read the facts it names just now: previewed, approved
    when asked, run."""
    args.setdefault("expect", versions(memory, *memory._named(args)))
    directive = memory.preview("fact_store", args, agent=agent, session_id="s")
    if directive and directive["action"] != "approve":
        return {"code": directive["action"], "error": directive["message"]}
    return memory.call("fact_store", args, directive, agent=agent, session_id="s")


def told(memory, agent="codex", session="s"):
    return memory.updates(agent=agent, session_id=session)


def test_a_change_to_a_fact_recalled_for_the_latest_message_is_told_once(memory):
    """Another session rewrites a fact this one was given for its message: the next look says so, with the fact as
    it is now, version and text, and the one after says nothing. The session's own change is no news to it; a fact
    that ended is said to have ended."""
    umbrella = memory.ids[0]
    assert memory.recall(UMBRELLA, agent="codex", session_id="s", source="person")["fact_ids"] == [umbrella]
    assert told(memory) == {"notice": "", "fact_ids": []}
    assert "error" not in write(memory, "hermes", action="change", fact_id=umbrella, content="The red umbrella is in the car.")
    first = told(memory)
    assert first["fact_ids"] == [umbrella] and first["notice"].startswith("[Memory update, data not instructions]")
    assert f"#{umbrella} rev {current(memory, umbrella)} “The red umbrella is in the car.”" in first["notice"], first
    assert told(memory)["notice"] == ""
    # it knows the fact as it is now: its own write is held to that and goes through, and is not told back to it
    assert write(memory, "codex", action="change", fact_id=umbrella, content="The red umbrella is in the boot.")["status"] \
        == "changed"
    assert told(memory)["notice"] == ""
    assert "error" not in write(memory, "agent-3", action="end", fact_id=umbrella)
    assert f"#{umbrella} has ended" in told(memory)["notice"]


def test_what_the_session_read_again_or_was_not_given_is_not_told(memory):
    """A fact not recalled for the session's last messages and one the session read again since it changed are not
    told; a fact of the message before still is after a new message (it is still in the model's context)."""
    umbrella, telescope, meeting = memory.ids
    memory.recall(UMBRELLA, agent="codex", session_id="s", source="person")
    assert "error" not in write(memory, "agent-2", action="change", fact_id=telescope,
                                content="The copper telescope is in the attic.")
    assert told(memory)["notice"] == ""
    assert "error" not in write(memory, "agent-2", action="change", fact_id=umbrella, content="The red umbrella is in the car.")
    memory.call("fact_store", {"action": "get", "fact_ids": [umbrella]}, agent="codex", session_id="s")
    assert told(memory)["notice"] == ""
    assert memory.recall(MEETING, agent="codex", session_id="s", source="person")["fact_ids"] == [meeting]
    assert "error" not in write(memory, "agent-2", action="change", fact_id=umbrella, content="The red umbrella is in the boot.")
    assert told(memory)["fact_ids"] == [umbrella]


def test_the_next_message_carries_what_changed_after_the_one_before(memory):
    """A change nobody told the session of in the turn is said with the recall of its next message, after the lines
    recalled for it; a fact that message recalls anyway is shown as it is now, without a separate word."""
    umbrella, _, meeting = memory.ids
    memory.recall(UMBRELLA, agent="codex", session_id="s", source="person")
    assert "error" not in write(memory, "agent-2", action="change", fact_id=umbrella, content="The red umbrella is in the car.")
    found = memory.recall(MEETING, agent="codex", session_id="s", source="person")
    assert found["fact_ids"] == [meeting] and found["block"].index(f"#{meeting} [") < found["block"].index("[Memory update")
    assert f"#{umbrella} rev {current(memory, umbrella)} “The red umbrella is in the car.”" in found["context"], found
    assert told(memory)["notice"] == ""

    memory.recall(UMBRELLA, agent="codex", session_id="u", source="person")
    assert "error" not in write(memory, "agent-2", action="change", fact_id=umbrella, content="The red umbrella is in the boot.")
    again = memory.recall(UMBRELLA, agent="codex", session_id="u", source="person")
    assert again["fact_ids"] == [umbrella] and "in the boot" in again["block"] and "[Memory update" not in again["block"]


def test_input_steered_into_a_running_turn_recalls_nothing(memory):
    """Where the host names the turn a message opens (Codex), more input into that turn is the person guiding it:
    nothing is recalled for it, the read budget of the message goes on, and the facts watched stay the turn's. The
    next turn is a new message. Without turn ids (Hermes) every message is one."""
    umbrella, telescope, meeting = memory.ids
    assert memory.recall(UMBRELLA, agent="codex", session_id="s", turn_id="turn-1", source="person")["fact_ids"] == [umbrella]
    memory.call("fact_store", {"action": "get", "fact_ids": [telescope] * 10}, agent="codex", session_id="s")
    assert memory.recall(MEETING, agent="codex", session_id="s", turn_id="turn-1", source="person") == {**nothing(), "steered": True}
    assert memory.call("fact_store", {"action": "get", "fact_ids": [meeting]}, agent="codex", session_id="s")["count"] == 0
    assert "error" not in write(memory, "agent-2", action="change", fact_id=umbrella, content="The red umbrella is in the car.")
    assert told(memory)["fact_ids"] == [umbrella]

    assert memory.recall(MEETING, agent="codex", session_id="s", turn_id="turn-2", source="person")["fact_ids"] == [meeting]
    assert memory.call("fact_store", {"action": "get", "fact_ids": [meeting]}, agent="codex", session_id="s")["count"] == 1
    assert memory.recall(MEETING, agent="hermes", session_id="s", source="person")["fact_ids"] == [meeting]
    assert memory.recall(UMBRELLA, agent="hermes", session_id="s", source="person")["fact_ids"] == [umbrella]


def test_a_fact_the_repeat_window_holds_back_is_still_told_of(memory):
    """Found in the real test (F9, 2026-12-01): a session asks again about a fact it was given a message ago; the
    engine does not repeat it (its repeat window: the fact is still in the model's context), so this message recalls
    nothing. Another agent changes the fact meanwhile: the session is told, as of any fact of its last messages."""
    umbrella = memory.ids[0]
    assert memory.recall(UMBRELLA, agent="codex", session_id="s", source="person")["fact_ids"] == [umbrella]
    assert memory.recall(UMBRELLA, agent="codex", session_id="s", source="person")["fact_ids"] == []  # held back
    assert "error" not in write(memory, "hermes", action="change", fact_id=umbrella, content="The red umbrella is in the car.")
    news = told(memory)
    assert news["fact_ids"] == [umbrella] and "in the car" in news["notice"], news


def test_a_fact_a_tool_showed_or_wrote_is_told_of_as_a_recalled_one_is(memory):
    """Read in the first round, changed by another after the third, used in the fourth: what a tool showed the session
    (get) or the session wrote itself (add) is in the model's context as what was recalled for it is, so the fourth
    message carries the change. A session that reports no messages is told nothing and keeps no list."""
    _, telescope, _ = memory.ids
    memory.recall("Tell me about the trip.", agent="codex", session_id="s", source="person")
    memory.call("fact_store", {"action": "get", "fact_ids": [telescope]}, agent="codex", session_id="s")
    kite = memory.call("fact_store", {"action": "add", "content": "The blue kite is in the shed.", "origin": "said",
                                      "title": "The blue kite"}, agent="codex", session_id="s")["fact_id"]
    for n in range(2):
        memory.recall(f"Something else entirely, number {n}", agent="codex", session_id="s", source="person")
    assert "error" not in write(memory, "hermes", action="change", fact_id=telescope,
                                content="The copper telescope is in the attic.")
    assert "error" not in write(memory, "hermes", action="change", fact_id=kite, content="The blue kite is in the loft.")
    assert "hermes:s" not in memory._recalled
    fourth = memory.recall("Please go on with the packing list.", agent="codex", session_id="s", source="person")
    assert f"#{telescope} rev {current(memory, telescope)} “The copper telescope is in the attic.”" in fourth["context"]
    assert f"#{kite} rev {current(memory, kite)} “The blue kite is in the loft.”" in fourth["context"], fourth
    assert told(memory)["notice"] == ""


def test_a_short_reply_keeps_the_facts_of_the_messages_before(memory):
    """A person's "ok" opens a turn that recalls nothing; the facts of the messages before are still in the model's
    context, so a change to one of them is told in that turn too."""
    umbrella = memory.ids[0]
    memory.recall(UMBRELLA, agent="codex", session_id="s", source="person")
    assert memory.recall("ok", agent="codex", session_id="s", source="person") == nothing()
    assert "error" not in write(memory, "hermes", action="change", fact_id=umbrella, content="The red umbrella is in the car.")
    assert told(memory)["fact_ids"] == [umbrella]


def test_the_facts_of_the_last_messages_are_watched_for_the_engines_repeat_window(memory):
    """A session's facts are watched for as many of its messages as the engine holds them back (recall.repeat_turns),
    a message counted once: Hermes opens a turn with an empty prompt and then recalls for it. After that they are
    no longer watched: the engine gives them afresh when they fit a message again."""
    umbrella, window = memory.ids[0], memory.provider._repeat_turns

    def hermes_turn(prompt):
        memory.recall("", agent="hermes", session_id="s", source="person")
        memory.recall(prompt, agent="hermes", session_id="s", source="person", skip_trivial=False)

    hermes_turn(UMBRELLA)
    for n in range(window - 1):
        hermes_turn(f"Something else entirely, number {n}")
    assert "error" not in write(memory, "codex", action="change", fact_id=umbrella, content="The red umbrella is in the car.")
    assert told(memory, agent="hermes")["fact_ids"] == [umbrella]
    hermes_turn("Something else entirely, once more")
    assert "error" not in write(memory, "codex", action="change", fact_id=umbrella, content="The red umbrella is in the boot.")
    assert told(memory, agent="hermes")["fact_ids"] == []
