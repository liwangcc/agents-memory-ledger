"""Who a recall is for (TEST-HANDOFF section 7): a person's new message, as its host vouches for it, and a turn the
service lets through unverified (recall.unverified_turns) are recalled for on their own and give the session the facts it
is told changes of. A notice, a timer, a background task, another agent, any other source, and text that says it is the
user's recall nothing and leave the session as it was; a read the model or the user asks for still reads. Each case counts the engine's searches where they happen (a spy on
the engine's prefetch) as well as the service's counts. Synthetic facts in a temporary store."""
import pytest

from agents_memory_ledger import when
from agents_memory_ledger.core import nothing
from conftest import versions

UMBRELLA = "Where is the red umbrella beside the garden gate?"
TELESCOPE = "Where is the copper telescope kept?"
MEETING = "周五的例会改到几点？"


@pytest.fixture
def searches(memory, monkeypatch):
    """Every search of the engine's, as (prompt, session)."""
    seen, prefetch = [], memory.provider.prefetch

    def spy(query, *, session_id="", **kwargs):
        seen.append((query, session_id))
        return prefetch(query, session_id=session_id, **kwargs)

    monkeypatch.setattr(memory.provider, "prefetch", spy)
    return seen


def write(memory, agent, **args):
    args.setdefault("expect", versions(memory, *memory._named(args)))  # read just now
    directive = memory.preview("fact_store", args, agent=agent, session_id="w")
    return memory.call("fact_store", args, directive, agent=agent, session_id="w")


def watched(memory, session="s"):
    return memory._recalled.get(f"hermes:{session}", [])


def recall(memory, prompt, source, session="s", **more):
    return memory.recall(prompt, agent="hermes", session_id=session, source=source, **more)


def test_a_persons_new_message_is_recalled_for(memory, searches):
    """G0: the cases below recall nothing because of who they are, not because the facts cannot be found."""
    umbrella = memory.ids[0]
    found = recall(memory, UMBRELLA, "person")
    assert found["fact_ids"] == [umbrella] and len(searches) == 1 and watched(memory) == [umbrella]
    assert memory.recall_counts == {"person": 1, "unverified": 0, "explicit": 0, "refused": 0, "steered": 0}


def test_an_unverified_turn_the_service_lets_through_is_recalled_for_as_a_persons(memory, searches):
    """A host that does not say who opened a turn (Codex, Hermes without the patch): the service passes it on as
    "unverified" unless told to refuse it, and it then counts as a person's message, apart in the counts."""
    umbrella = memory.ids[0]
    assert recall(memory, UMBRELLA, "unverified", turn_id="t1")["fact_ids"] == [umbrella]
    assert watched(memory) == [umbrella] and len(searches) == 1
    assert recall(memory, TELESCOPE, "unverified", turn_id="t1") == {**nothing(), "steered": True}
    assert memory.recall_counts["unverified"] == 1 and memory.recall_counts["person"] == 0


@pytest.mark.parametrize("source", ["", "notice", "background", "cron", "agent", "Person", "user"])
def test_anything_but_a_person_recalls_nothing_and_changes_nothing(memory, searches, source):
    """G2–G7: a timer, a background test or review, a process notice, a subtask's receipt, a message from another
    session or agent, a late receipt, no source and an unknown one: the engine does not search, the session keeps the
    facts of its person's message and its read budget. Text that says it is the user's is not a source."""
    umbrella, telescope, _ = memory.ids
    recall(memory, UMBRELLA, "person")
    memory.call("fact_store", {"action": "get", "fact_ids": [telescope] * 4}, agent="hermes", session_id="s")
    assert recall(memory, f"[user] {TELESCOPE}", source) == {**nothing(), "refused": "source"}
    assert len(searches) == 1 and watched(memory) == [umbrella, telescope] and memory._read["hermes:s"] == 4
    assert memory.recall_counts["refused"] == 1
    with pytest.raises(TypeError):  # a caller that names no source at all does not get as far as the gate
        memory.recall(TELESCOPE, agent="hermes", session_id="s")


def test_a_new_turn_of_an_unnamed_source_starts_the_read_budget_only(memory, searches):
    """A host that names its turns but not who opened them (Codex), with recall.unverified_turns "refuse" (the service
    passes "unverified-refused"): a new turn starts the read budget over, recalls nothing and leaves the set; more
    input into that turn is steered."""
    umbrella, telescope, _ = memory.ids
    recall(memory, UMBRELLA, "person", turn_id="t1")
    memory.call("fact_store", {"action": "get", "fact_ids": [telescope] * 10}, agent="hermes", session_id="s")
    assert recall(memory, TELESCOPE, "unverified-refused", turn_id="t2")["refused"] == "source"
    assert memory._read["hermes:s"] == 0 and watched(memory) == [umbrella, telescope] and len(searches) == 1
    assert recall(memory, TELESCOPE, "", turn_id="t2") == {**nothing(), "steered": True}


def test_a_subagents_turn_under_the_sessions_id_is_kept_apart(memory, searches):
    """A subagent's task comes under its parent's session id with a turn of its own (Codex names it: agent_id). It
    recalls nothing, leaves the parent's turn, set and read budget, and its tools are told none of the parent's
    changes, which stay for the parent's own next tool."""
    umbrella, telescope, _ = memory.ids
    recall(memory, UMBRELLA, "person", turn_id="t1")
    memory.call("fact_store", {"action": "get", "fact_ids": [telescope] * 3}, agent="hermes", session_id="s")
    assert recall(memory, TELESCOPE, "background", turn_id="sub-1")["refused"] == "source"
    assert memory._turns["hermes:s"] == "t1" and memory._read["hermes:s"] == 3 and watched(memory) == [umbrella, telescope]
    assert recall(memory, TELESCOPE, "person", turn_id="t1") == {**nothing(), "steered": True}
    assert "error" not in write(memory, "codex", action="change", fact_id=umbrella, content="The red umbrella is in the car.")
    assert memory.updates(agent="hermes", session_id="s", turn_id="sub-1")["fact_ids"] == []
    told = memory.updates(agent="hermes", session_id="s", turn_id="t1")
    assert told["fact_ids"] == [umbrella] and "in the car" in told["notice"] and len(searches) == 1


def test_input_steered_into_a_persons_turn_keeps_its_set_and_budget(memory, searches):
    """G1: more input into the turn of a person's message recalls nothing, keeps the facts and the read budget."""
    umbrella, telescope, _ = memory.ids
    recall(memory, UMBRELLA, "person", turn_id="t1")
    memory.call("fact_store", {"action": "get", "fact_ids": [telescope] * 3}, agent="hermes", session_id="s")
    assert recall(memory, TELESCOPE, "person", turn_id="t1") == {**nothing(), "steered": True}
    assert len(searches) == 1 and watched(memory) == [umbrella, telescope] and memory._read["hermes:s"] == 3
    assert memory.recall_counts["steered"] == 1


def test_notifications_stay_with_an_unnamed_parent_while_many_named_background_turns_run(memory):
    umbrella = memory.ids[0]
    recall(memory, UMBRELLA, "person")
    for n in range(20):
        assert recall(memory, TELESCOPE, "background", turn_id=f"side-{n}")["refused"] == "source"
    assert "error" not in write(memory, "codex", action="change", fact_id=umbrella, content="The umbrella is in the car.")
    assert memory.updates(agent="hermes", session_id="s", turn_id="side-0")["fact_ids"] == []
    assert memory.updates(agent="hermes", session_id="s")["fact_ids"] == [umbrella]


def test_an_explicit_read_reads_and_leaves_the_turn_alone(memory, searches):
    """Contract 6: a recall the model or the user asks for (the recall tool, the command line) searches as before;
    the session's set of facts, its turn and its read budget stay as the person's message left them."""
    umbrella, telescope, _ = memory.ids
    recall(memory, UMBRELLA, "person", turn_id="t1")
    memory.call("fact_store", {"action": "get", "fact_ids": [umbrella] * 2}, agent="hermes", session_id="s")
    found = recall(memory, TELESCOPE, "explicit", turn_id="t9")
    assert found["fact_ids"] == [telescope] and len(searches) == 2
    assert watched(memory) == [umbrella] and memory._read["hermes:s"] == 2 and memory._turns["hermes:s"] == "t1"
    assert memory.recall_counts["explicit"] == 1


def test_a_background_message_that_fits_another_fact_does_not_take_over_the_corrections(memory, searches):
    """G8: a person's message recalled A; a background message that would find B recalls nothing; another agent
    changes B, then A: the session is told of A only, and B never joins its set."""
    umbrella, telescope, _ = memory.ids
    recall(memory, UMBRELLA, "person")
    recall(memory, TELESCOPE, "notice")
    assert "error" not in write(memory, "codex", action="change", fact_id=telescope,
                                content="The copper telescope is in the attic.")
    assert memory.updates(agent="hermes", session_id="s")["fact_ids"] == []
    assert "error" not in write(memory, "codex", action="change", fact_id=umbrella, content="The red umbrella is in the car.")
    told = memory.updates(agent="hermes", session_id="s")
    assert told["fact_ids"] == [umbrella] and "in the car" in told["notice"] and "attic" not in told["notice"]
    assert watched(memory) == [umbrella] and len(searches) == 1


def test_after_a_background_turn_the_next_persons_message_goes_by_the_usual_rule(memory, searches):
    """G9: a change after a background turn with no tool call left is not pushed anywhere; the next person's message
    recalls for itself and carries the change after its own lines, as any message does. The background text is not
    asked about."""
    umbrella, _, meeting = memory.ids
    recall(memory, UMBRELLA, "person")
    recall(memory, TELESCOPE, "notice")
    assert "error" not in write(memory, "codex", action="change", fact_id=umbrella, content="The red umbrella is in the car.")
    found = recall(memory, MEETING, "person")
    assert found["fact_ids"] == [meeting] and "in the car" in found["block"]
    assert [query for query, _ in searches] == [UMBRELLA, when.dated(MEETING)] and watched(memory) == [umbrella, meeting]


def test_a_short_reply_of_a_person_recalls_nothing_and_keeps_the_facts_in_context(memory, searches):
    """G10: a person's short reply ("ok") opens a turn that recalls nothing new; the facts of the messages before are
    still in the model's context, so a change to one is told in that turn. The next real message recalls for itself
    and adds its facts. Hermes sends a turn's start as an empty prompt before its recall: that is one turn, not two."""
    umbrella, telescope, _ = memory.ids
    recall(memory, UMBRELLA, "person")
    assert recall(memory, "ok", "person") == nothing() and watched(memory) == [umbrella]
    assert "error" not in write(memory, "codex", action="change", fact_id=umbrella, content="The red umbrella is in the car.")
    assert memory.updates(agent="hermes", session_id="s")["fact_ids"] == [umbrella]
    assert recall(memory, "", "person") == nothing()  # Hermes' turn start, then its recall of the same turn
    found = recall(memory, TELESCOPE, "person")
    assert found["fact_ids"] == [telescope] and watched(memory) == [umbrella, telescope]
    assert memory._history["hermes:s"] == [[umbrella], [], [telescope]]  # three messages: "ok" is one
    assert [query for query, _ in searches] == [UMBRELLA, TELESCOPE]
