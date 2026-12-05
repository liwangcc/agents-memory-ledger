"""A fact is at most 500 characters and recall shows it whole: the engine cut every recalled line at 300 while it took
facts of up to 1000, so half of a real store's facts reached the model cut off. Synthetic facts."""
from conftest import add, versions

KETTLE = ("The zephyr kettle routine: " + " ".join(f"step{n} pour water to mark {n} and wait {n} seconds" for n in range(9))
          + " then serve.")
assert 300 < len(KETTLE) <= 500, len(KETTLE)


def test_a_fact_longer_than_300_characters_is_recalled_whole(memory):
    fact = add(memory, KETTLE)
    found = memory.recall("How does the zephyr kettle routine go?", agent="codex", session_id="s", source="person")
    assert found["fact_ids"] == [fact] and KETTLE in found["context"] and "…" not in found["context"], found["context"]


def test_a_fact_text_over_500_characters_is_refused_and_nothing_is_written(memory):
    umbrella = memory.ids[0]
    long = ("Kettle shelf note " * 40)[:501]
    added = memory.call("fact_store", {"action": "add", "content": long, "origin": "said"})
    assert added.get("code") == "invalid" and "501 characters; at most 500" in added["error"], added
    assert "keep it as a fact's document: add {content, title, document}" in added["error"]  # longer material: its document
    for action in ("change", "correct"):
        args = {"action": action, "fact_id": umbrella, "content": long, "expect": versions(memory, umbrella)}
        assert memory.preview("fact_store", args)["action"] == "invalid"
        assert memory.call("fact_store", args)["code"] == "invalid"
    assert memory.call("fact_store", {"action": "get", "fact_ids": [umbrella]})["facts"][0]["content"] == \
        "The red umbrella is beside the garden gate."
    assert memory.lock_counts["writes"] == 0  # refused as invalid: not a decided write
    spaced = long[:498] + " \n\t " + "z"  # 500: whitespace runs count as one space, as recall lays the line out
    assert memory.call("fact_store", {"action": "add", "title": "Kettle shelf",
        "content": spaced, "origin": "said"}).get("status") == "added"
    store = next(t for t in memory.tool_schemas() if t["name"] == "fact_store")
    assert "at most 500 characters" in store["parameters"]["properties"]["content"]["description"]
