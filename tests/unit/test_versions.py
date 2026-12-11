"""Optimistic locking with the revision in the request: a fact's file and every result that shows a fact carry its
revision (rev), and a write to facts it names gives the revision of each as it read it (expect), or is refused and
shown them as they are now. Synthetic facts in a temporary store."""
import re

UMBRELLA = "Where is the red umbrella beside the garden gate?"


def current(memory, fact):
    """The fact's revision now: the rev line of its file."""
    rev = memory._versions([fact])[fact]
    assert rev is None or f"\nrev: {rev}\n" in (memory.data_dir / "facts" / f"{fact}.md").read_text(encoding="utf-8")
    return rev


def write(memory, agent, **args):
    """A write as an agent's session asks for it: previewed, approved when asked, run. What it was refused with
    ({code, error}), or the engine's answer. Without expect it gives the versions the facts are at: it read them just
    now."""
    if "expect" not in args:
        args["expect"] = {str(fact): current(memory, fact) for fact in memory._named(args)}
    directive = memory.preview("fact_store", args, agent=agent, session_id="s")
    if directive and directive["action"] != "approve":
        return {"code": directive["action"], "error": directive["message"]}
    return memory.call("fact_store", args, directive, agent=agent, session_id="s")


def read(memory, agent, fact):
    return memory.call("fact_store", {"action": "get", "fact_ids": [fact]}, agent=agent, session_id="s")["facts"][0]


def test_recall_reads_and_writes_show_each_facts_version(memory):
    """A recalled line carries the fact's revision, and reads put rev beside each fact shown as it is now: a write
    to a fact gives back the one it saw, without reading again; a write says the revisions it made (revs). A
    search shows of each fact what get does and none of the store's bookkeeping. The tool description says how."""
    umbrella = memory.ids[0]
    first = current(memory, umbrella)
    found = memory.recall(UMBRELLA, agent="codex", session_id="a", source="person")
    assert re.search(rf"^- #{umbrella} \[\d\.\d rev {first}\] The red umbrella", found["block"], re.M), found["block"]
    assert found["facts"][0]["rev"] == first
    assert read(memory, "codex", umbrella)["rev"] == first
    searched = memory.call("fact_store", {"action": "search", "query": "red umbrella"}, agent="codex", session_id="a")
    assert searched["results"][0]["rev"] == first
    assert set(searched["results"][0]) == {"fact_id", "content", "trust_score", "origin", "rev"}, searched
    changed = write(memory, "codex", action="change", fact_id=umbrella, content="The red umbrella is in the hallway.")
    assert changed["status"] == "changed" and changed["revs"] == {str(umbrella): current(memory, umbrella)}
    assert current(memory, umbrella) != first
    added = memory.call("fact_store", {"action": "add", "title": "Pond pump",
        "content": "The pond pump runs at dawn.", "origin": "said"})
    assert added["revs"] == {str(added["fact_id"]): current(memory, added["fact_id"])}
    store = next(schema for schema in memory.tool_schemas() if schema["name"] == "fact_store")
    described = store["parameters"]["properties"]["expect"]["description"]
    assert described.startswith("Required") and "last-read rev" in described


def test_an_old_version_is_refused_unasked_and_the_current_one_goes_through(memory):
    """expect: {"<fact_id>": <version_id>}. A session that never read the fact gives an old version: refused before
    anyone is asked, nothing written. It gives the current one: previewed, approved, written."""
    fact = memory.ids[0]
    old = current(memory, fact)
    assert "error" not in write(memory, "agent-2", action="change", fact_id=fact, content="The red umbrella is in the car.")
    new = current(memory, fact)
    attic = {"action": "change", "fact_id": fact, "content": "The red umbrella is in the attic."}
    assert memory.preview("fact_store", {**attic, "expect": {str(fact): old}}, agent="agent-3",
                          session_id="s")["action"] == "changed"
    refused = memory.call("fact_store", {**attic, "expect": {str(fact): old}}, agent="agent-3", session_id="s")
    assert refused["code"] == "changed" and "The red umbrella is in the car." not in refused["error"], refused
    assert read(memory, "agent-9", fact)["content"] == "The red umbrella is in the car."
    assert write(memory, "agent-3", **attic, expect={str(fact): new}).get("status") == "changed"
    assert read(memory, "agent-9", fact)["content"] == "The red umbrella is in the attic."


def test_what_the_session_was_shown_plays_no_part_only_the_versions_given(memory):
    """A session last shown an old version that gives the current one goes through; one shown the current version
    that gives an old one is refused. No guess at the session a call comes from can change that."""
    fact = memory.ids[0]
    old = current(memory, fact)
    read(memory, "agent-1", fact)  # shown the version before agent 2's change
    assert "error" not in write(memory, "agent-2", action="change", fact_id=fact, content="The red umbrella is in the car.")
    read(memory, "agent-4", fact)  # shown the current version
    cellar = {"action": "change", "fact_id": fact, "content": "The red umbrella is in the cellar."}
    assert write(memory, "agent-4", **cellar, expect={str(fact): old})["code"] == "changed"
    assert write(memory, "agent-1", **cellar, expect={str(fact): current(memory, fact)}).get("status") == "changed"


def test_a_write_without_versions_is_refused_and_shown_the_facts_as_they_are_now(memory):
    """No expect, or a fact a call names without its version in expect: nothing is written, the call is told each such
    fact as it is now, version and text, and the write on that goes through. A preview says to read them first. A
    write that names no fact (an add) needs no version."""
    umbrella, telescope, _ = memory.ids
    attic = {"action": "change", "fact_id": umbrella, "content": "The red umbrella is in the attic."}
    previewed = memory.preview("fact_store", attic, agent="agent-1", session_id="s")
    assert previewed["action"] == "changed" and "last-read rev" in previewed["message"]
    assert "fact_store get" in previewed["message"] and "garden gate" not in previewed["message"], previewed
    refused = memory.call("fact_store", attic, agent="agent-1", session_id="s")
    now = current(memory, umbrella)
    assert refused["code"] == "changed" and "garden gate" not in refused["error"]
    assert read(memory, "agent-9", umbrella)["content"] == "The red umbrella is beside the garden gate."
    assert write(memory, "agent-1", **attic, expect={str(umbrella): now}).get("status") == "changed"

    batch = {"action": "forget_many", "fact_ids": [umbrella, telescope], "expect": {str(umbrella): current(memory, umbrella)}}
    partly = memory.call("fact_store", batch, agent="agent-1", session_id="s")
    assert partly["code"] == "changed" and f"#{telescope}" in partly["error"], partly
    assert f"#{umbrella} " not in partly["error"] and read(memory, "agent-9", telescope)  # nothing deleted
    assert "error" not in memory.call("fact_store", {"action": "add", "title": "Pond pump",
        "content": "The pond pump runs at dawn.",
                                                     "origin": "said"}, agent="agent-1", session_id="s")


def test_one_call_that_names_several_facts(memory):
    """A batch deletion and a merge give a version for each fact they name. One of them moved on: nothing is done,
    and the refusal speaks of that one alone. All current: it goes through. A copy merged away is said to be."""
    umbrella, telescope, meeting = memory.ids
    old = {fact: current(memory, fact) for fact in memory.ids}
    attic = "The copper telescope is in the attic."
    assert "error" not in write(memory, "agent-2", action="change", fact_id=telescope, content=attic)
    batch = {"action": "forget_many", "fact_ids": [umbrella, telescope],
             "expect": {str(umbrella): old[umbrella], str(telescope): old[telescope]}}
    assert memory.preview("fact_store", batch, agent="agent-1", session_id="s")["action"] == "changed"
    refused = memory.call("fact_store", batch, agent="agent-1", session_id="s")
    assert refused["code"] == "changed" and f"#{telescope}" in refused["error"] and attic not in refused["error"]
    assert f"#{umbrella}" not in refused["error"], refused
    assert current(memory, umbrella) == old[umbrella] and read(memory, "agent-1", telescope)["content"] == attic

    merge = {"action": "merge", "fact_id": umbrella, "from": [meeting],
             "expect": {str(umbrella): old[umbrella], str(meeting): old[meeting]}}
    merged = write(memory, "agent-1", **merge)
    assert merged.get("merged") == [meeting] and merged["revs"] == {str(umbrella): current(memory, umbrella)}, merged
    assert current(memory, umbrella) != old[umbrella]  # it took the other's keywords: its file says so
    again = memory.call("fact_store", {"action": "forget", "fact_id": meeting, "expect": {str(meeting): old[meeting]}},
                        agent="agent-1", session_id="s")
    assert again["code"] == "changed" and f"#{meeting}" in again["error"], again


def test_a_conflict_returns_no_fact_or_revision_and_spends_no_read(memory):
    fact = memory.ids[0]
    old = current(memory, fact)
    text = "The red umbrella is in the car."
    assert write(memory, "a", action="change", fact_id=fact, content=text)["status"] == "changed"
    args = {"action": "end", "fact_id": fact, "expect": {str(fact): old}}
    memory.recall("ok", agent="b", session_id="s", source="person")
    refused = memory.call("fact_store", args, agent="b", session_id="s")
    assert refused["code"] == "changed"
    assert text not in refused["error"] and not re.search(r"rev \d", refused["error"])
    assert memory.preview("fact_store", args)["message"] == refused["error"]
    assert memory._read["b:s"] == 0
    assert read(memory, "b", fact)["content"] == text


def test_versions_that_cannot_be_read_are_refused(memory):
    fact = memory.ids[0]
    for field in ("fact_id", "limit"):
        args = {"action": "list", field: float(2**53)}
        assert memory.call("fact_store", args)["code"] == "invalid"
    for expect in ({}, [], {"umbrella": 1}, {str(fact): "1"}, {str(fact): True}):
        args = {"action": "change", "fact_id": fact, "content": "The red umbrella is in the car.", "expect": expect}
        assert memory.call("fact_store", args)["code"] == "invalid", expect
        assert memory.preview("fact_store", args)["action"] == "invalid", expect
    assert read(memory, "agent-1", fact)["content"] == "The red umbrella is beside the garden gate."


def test_writes_to_existing_facts_are_counted_by_the_versions_they_give(memory):
    """Each write to an existing fact counts once, when it is decided (not its preview, not the call that is told
    to ask first); the versions it gave, and whether they were current; one refused for giving none counts as without.
    Reads, new facts and input refused as invalid do not."""
    umbrella, telescope, _ = memory.ids
    given = {str(umbrella): current(memory, umbrella)}
    hallway = {"action": "change", "fact_id": umbrella, "content": "The red umbrella is in the hallway.", "expect": given}
    assert memory.call("fact_store", hallway, agent="a", session_id="s")["code"] == "approval_required"
    assert write(memory, "a", **hallway).get("status") == "changed"
    car = {**hallway, "content": "The red umbrella is in the car."}  # the version it gives is an old one now
    memory.call("fact_store", car, agent="a", session_id="s")
    keywords = {"action": "update", "fact_id": telescope, "keywords": ["telescope", "optics"]}  # runs unasked
    assert memory.call("fact_store", keywords, agent="a", session_id="s")["code"] == "changed"  # no version given
    assert "error" not in memory.call("fact_store", {**keywords, "expect": {str(telescope): current(memory, telescope)}},
                                      agent="a", session_id="s")
    memory.call("fact_store", {**hallway, "expect": {"x": 1}}, agent="a", session_id="s")  # refused as invalid
    memory.call("fact_store", {"action": "add", "title": "Pond pump",
        "content": "The pond pump runs at dawn.", "origin": "said"})
    memory.call("fact_store", {"action": "search", "query": "umbrella"})
    assert memory.lock_counts == {"writes": 4, "with_version": 3, "version_current": 2}, memory.lock_counts


def test_every_existing_fact_write_compares_and_advances_the_persisted_revision(memory):
    first, second, third = memory.ids
    def exercise(action, ids, **fields):
        heads = memory._revisions.latest(ids)
        expect = {str(i): heads[i] for i in ids}
        args = {"action": action, **fields}
        before = memory._revisions.top()
        for given in ({}, {"expect": {**expect, str(ids[-1]): before + 1000}}):
            assert memory.preview("fact_store", {**args, **given})["action"] == "changed"
            assert memory.call("fact_store", {**args, **given})["code"] == "changed"
            assert memory._revisions.top() == before
        args["expect"] = expect
        preview = memory.preview("fact_store", args)
        result = memory.call("fact_store", args, preview)
        assert "error" not in result, result
        assert memory._revisions.top() > before
        return result

    exercise("update", [first], fact_id=first, keywords=["rain", "umbrellas"])
    exercise("correct", [first], fact_id=first, content="The umbrella is green.")
    exercise("change", [first], fact_id=first, content="The umbrella is beside the porch.")
    ended = exercise("end", [first], fact_id=first)
    history = memory.call("fact_store", {"action": "history", "fact_id": first})
    assert history["rev"] == ended["revs"][str(first)] > 0
    exercise("revert", [first], fact_id=first)
    exercise("merge", [first, second], fact_id=first, **{"from": [second]})
    assert memory.call("fact_store", {"action": "history", "fact_id": second})["rev"] > 0
    exercise("forget", [third], fact_id=third)
    fourth = memory.call("fact_store", {"action": "add", "title": "Quay bell", "content": "The quay bell rings at noon."})
    exercise("forget_many", [first, fourth["fact_id"]], fact_ids=[first, fourth["fact_id"]])
    assert not memory._revisions.latest([first, second, third, fourth["fact_id"]])


def test_a_revision_write_failure_rolls_back_the_fact_and_shared_cache(memory, monkeypatch):
    import pytest

    fact = memory.ids[0]
    args = {"action": "change", "fact_id": fact, "content": "The umbrella is beside the porch.",
            "expect": {str(fact): current(memory, fact)}}
    approved = memory.preview("fact_store", args)
    old = read(memory, "reader", fact)
    heads = memory._revisions.now
    record = memory._revisions.record

    def fail_after_insert(*a, **kw):
        record(*a, **kw)
        raise RuntimeError("simulated commit interruption")

    with monkeypatch.context() as scoped:
        scoped.setattr(memory._revisions, "record", fail_after_insert)
        with pytest.raises(RuntimeError, match="simulated"):
            memory.call("fact_store", args, approved)
    assert memory._mapped._now is heads
    assert read(memory, "reader", fact)["rev"] == old["rev"] == heads[fact][0]
    assert read(memory, "reader", fact)["content"] == old["content"]
    assert memory.call("fact_store", args, approved)["revs"][str(fact)] > old["rev"]
