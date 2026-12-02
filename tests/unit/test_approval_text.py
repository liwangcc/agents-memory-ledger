"""The words of an approval (engine/semantic/approval_text.py): who asks and what, the facts in their own words, in
English by default or Chinese (approvals.language). Synthetic facts."""
from conftest import add, versions

from agents_memory_ledger import host

GATE = "The red umbrella is beside the garden gate."


def asked(memory, agent="hermes", **args) -> str:
    named = memory._named(args)
    return memory.preview("fact_store", {**args, **({"expect": versions(memory, *named)} if named else {})},
                          agent=agent)["message"]


def test_a_rewrite_says_who_asks_and_both_texts(memory, monkeypatch):
    umbrella = memory.ids[0]
    change = {"action": "change", "fact_id": umbrella, "content": "The red umbrella is in the hallway.",
              "keywords": ["umbrella"]}
    assert asked(memory, **change) == (f"Hermes wants to change a memory (#{umbrella}).\n\nNow: {GATE}\n"
                                       "New: The red umbrella is in the hallway.\n\nApproving allows this one action only.")
    assert asked(memory, "codex", **change).startswith("Codex wants to change")
    assert asked(memory, "hermes-desktop", **change).startswith("Hermes wants to change")
    monkeypatch.setattr(host, "language", "zh")
    assert asked(memory, **change) == (f"Hermes 想修改一条记忆（#{umbrella}）。\n\n原来：{GATE}\n"
                                       "改成：The red umbrella is in the hallway.\n\n同意只对这一次有效。")


def test_a_long_rewrite_shows_every_change_and_how_the_fact_starts(memory):
    head = "The greenhouse keeps the state of its three milestones in this order, each beside its name. "
    gap = "The notes between two milestones are long: who measured, on which day, with which instrument. "
    old = f"{head}Alpha is 0. {gap}Beta is 0. {gap}Gamma is 0."
    fact = add(memory, old)
    said = asked(memory, action="change", fact_id=fact, content=old.replace("Beta is 0", "Beta is 1"))
    assert "Only the part that differs is shown. The memory starts: The greenhouse keeps" in said, said
    assert "Now: …" in said and "Beta is 0" in said and "Beta is 1" in said and head not in said
    both = asked(memory, action="change", fact_id=fact, content=old.replace("Alpha is 0", "Alpha is 1").replace(
        "Gamma is 0", "Gamma is 1"))
    assert all(part in both for part in ("Alpha is 0", "Alpha is 1", "Beta is 0", "Gamma is 0", "Gamma is 1")), both


def test_a_deletion_lists_what_it_erases_with_what_was_merged_into_it(memory, monkeypatch):
    umbrella, telescope, meeting = memory.ids
    one = asked(memory, action="forget", fact_id=umbrella)
    assert one.startswith(f"Hermes wants to permanently delete a memory (#{umbrella}) and its whole history.\n"
                          "It cannot be recovered from the store (earlier backups are not affected).\n\n" + GATE), one
    merge = {"action": "merge", "fact_id": meeting, "from": [telescope]}
    said = asked(memory, **merge)
    assert f"Kept: #{meeting} 周五的例会" in said and f"Merged in: #{telescope} The copper telescope" in said, said
    assert "error" not in memory.call("fact_store", {**merge, "expect": versions(memory, meeting, telescope)},
                                      memory.preview("fact_store", {**merge, "expect": versions(
                                          memory, meeting, telescope)}))
    gone = asked(memory, action="forget", fact_id=meeting)
    assert "Merged into it earlier, and deleted with it (1):" in gone and f"#{telescope} The copper telescope" in gone
    crates = [add(memory, f"Synthetic crate {n} is stored in bay {n * 7}.") for n in range(23)]
    many = asked(memory, action="forget_many", fact_ids=crates)
    assert many.count("\n#") == 20 and f"And 3 more, by number: #{crates[20]}, #{crates[21]}, #{crates[22]}" in many
    monkeypatch.setattr(host, "language", "zh")
    assert "删除后在库里找不回（之前做过的备份不受影响）。" in asked(memory, action="forget", fact_id=umbrella)
    assert f"另外 3 条只列编号：#{crates[20]}、" in asked(memory, action="forget_many", fact_ids=crates)
