"""A new fact that says what a stored one says in other words: where a sidecar embeds, the add lists the stored one
with the facts its words found, and the model that added it decides. Synthetic facts in a temporary store; the
sidecar is a function."""
import sys

import numpy as np

from agents_memory_ledger import alike, sidecar

BROLLY = "The brolly stands by the entrance to the yard."


def add(memory, text):
    return memory.call("fact_store", {"action": "add", "content": text, "origin": "said", "title": text[:20]})


def test_an_add_lists_the_stored_facts_that_say_the_same_in_other_words(memory, monkeypatch):
    umbrella, telescope, meeting = memory.ids
    asked = []

    def near(route, body, timeout):  # as the sidecar: the new fact is in its index by now, and the closest of all
        asked.append((route, body))
        newest = max(row["fact_id"] for row in memory.provider._store.read("SELECT fact_id FROM facts"))
        return {"candidates": [{"fact_id": newest, "cos": 1.0}, {"fact_id": telescope, "cos": 0.84},
                               {"fact_id": umbrella, "cos": 0.91}, {"fact_id": meeting, "cos": 0.42}]}

    assert "similar" not in add(memory, "The kettle is on the top shelf.") and asked == []  # no sidecar: words alone
    monkeypatch.setattr(memory.provider, "_sem_enabled", True)
    monkeypatch.setattr(memory.provider, "_sidecar", near)
    out = add(memory, BROLLY)
    assert out["status"] == "added" and asked == [("/candidates", {"query": BROLLY, "tau": alike.COS, "limit": 4,
                                                                   "min_trust": 0.0})]
    # the closest first; not the new fact itself, nor one below the bar
    assert [(one["fact_id"], one["similarity"]) for one in out["similar"]] == [(umbrella, 0.91), (telescope, 0.84)]
    assert out["similar"][0]["content"] == "The red umbrella is beside the garden gate."
    assert f"forget {{fact_id: {out['fact_id']}}}" in out["hint"] and f"from: [{out['fact_id']}]" in out["hint"]

    # a fact the words found already is not listed twice
    again = add(memory, "The copper telescope is in the cedar cabinet now.")
    shown = [one["fact_id"] for key in ("similar", "possible_conflicts") for one in again.get(key, [])]
    assert again["status"] == "added" and shown.count(telescope) == 1 and umbrella in shown

    def down(route, body, timeout):
        raise OSError("the sidecar is gone")

    monkeypatch.setattr(memory.provider, "_sidecar", down)
    assert add(memory, "The lantern hangs in the boat shed.")["status"] == "added"  # stored all the same


def test_the_pairs_are_read_and_measured(tmp_path, monkeypatch, capsys):
    same, other = alike.pairs()
    assert len(same) > 20 and len(other) > 20 and all(one and two for one, two in same + other)

    def embed(url, store, route, body, timeout, **_):  # every text of a request apart from the others
        return 200, {"vectors": np.eye(16)[:len(body["texts"])].tolist()}

    monkeypatch.setattr(sidecar, "send", embed)
    monkeypatch.setattr(sidecar, "health", lambda url: {"model": "a model"})
    monkeypatch.setattr(sys, "argv", ["alike", "--data-dir", str(tmp_path)])
    alike.main()
    printed = capsys.readouterr().out
    assert "model: a model" in printed and f"cosine {alike.COS:.2f} (in use)" in printed
    assert f"shows 0 of {len(same)} pairs that say the same, and 0 of {len(other)} that do not" in printed
    assert f"0.000  {same[0][0]}  |  {same[0][1]}" in printed
