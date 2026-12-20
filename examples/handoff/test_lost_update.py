"""A repeatable read/read/write/verify/write/verify interleaving, with inspectable files.

No desktop clients are driven. Both participants prepare a replacement from the same snapshot.
The scheduler selects only who saves first. Both use the same decision and verification rules.
"""

import json
from pathlib import Path

import pytest

from agents_memory_ledger.core import Memory

OPEN = "FK27 | A=pending | B=pending | owner=none"


def record(folder, name, value):
    (folder / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class Markdown:
    def __init__(self, folder, protected):
        self.file = folder / "handoff.md"
        self.protected = protected
        self.file.write_text(f"rev: 1\n{OPEN}\n", encoding="utf-8")

    def read(self, actor):
        header, body = self.file.read_text(encoding="utf-8").splitlines()
        return {"rev": int(header.removeprefix("rev: ")), "content": body}

    def prepare(self, actor, old, text):
        draft = self.file.with_suffix(f".{actor}.tmp")
        draft.write_text(f"rev: {old['rev'] + 1}\n{text}\n", encoding="utf-8")

        def save():
            if not self.protected:
                draft.replace(self.file)
                return True
            # All writers cooperate. Compare and replace inside the same exclusive section.
            # The schedule here has no overlapping system calls or crashed lock holders.
            lock = self.file.with_suffix(".lock")
            lock.touch(exist_ok=False)
            try:
                if self.read(actor)["rev"] != old["rev"]:
                    return False
                draft.replace(self.file)
                return True
            finally:
                lock.unlink()

        return save


class Ledger:
    def __init__(self, memory, folder):
        self.memory, self.folder = memory, folder
        result = memory.call("fact_store", {"action": "add", "origin": "said", "title": "FK27", "content": OPEN})
        self.fid = result["fact_id"]

    def read(self, actor):
        args = {"action": "get", "fact_ids": [self.fid]}
        row = self.memory.call("fact_store", args, agent=actor, session_id=actor)["facts"][0]
        return {"rev": row["rev"], "content": row["content"]}

    def prepare(self, actor, old, text):
        args = {"action": "change", "fact_id": self.fid, "content": text, "expect": {str(self.fid): old["rev"]}}
        preview = self.memory.preview("fact_store", args, agent=actor, session_id=actor)
        assert preview["action"] == "approve"

        def save():
            out = self.memory.call("fact_store", args, preview, agent=actor, session_id=actor)
            record(self.folder, f"{actor}-rev{old['rev']}-response.json", out)
            if out.get("code") == "changed":
                return False
            assert out["status"] == "changed"
            return True

        return save


def worker(store, actor, folder):
    other = "B" if actor == "A" else "A"
    initial = store.read(actor)
    assert initial["content"] == OPEN
    proposal = OPEN.replace(f"{actor}=pending", f"{actor}=done").replace("owner=none", f"owner={other}")
    save = store.prepare(actor, initial, proposal)
    record(folder, f"{actor}-plan.json", {"read": initial, "draft": proposal})
    yield  # pause between the last read and the first write, as when two tool calls await approval
    accepted = save()
    seen = store.read(actor)
    record(folder, f"{actor}-readback.json", {"accepted": accepted, "read": seen})
    if accepted:
        assert seen["content"] == proposal
        return  # handed off and verified
    assert seen["content"] == OPEN.replace(f"{other}=pending", f"{other}=done").replace("owner=none", f"owner={actor}")
    claim = seen["content"].replace(f"{actor}=pending", f"{actor}=done")
    assert store.prepare(actor, seen, claim)()
    assert store.read(actor)["content"] == claim
    # An exclusive marker stands in for release. A second attempt would fail the test.
    with (folder / "claimed.txt").open("x", encoding="utf-8") as receipt:
        receipt.write(actor)


@pytest.mark.parametrize("mode", ["plain", "guarded", "ledger"])
@pytest.mark.parametrize("order", ["AB", "BA"])
def test_readback(tmp_path: Path, mode, order):
    memory = Memory(tmp_path / "database") if mode == "ledger" else None
    try:
        store = Ledger(memory, tmp_path) if memory else Markdown(tmp_path, mode == "guarded")
        jobs = [worker(store, agent, tmp_path) for agent in order]
        for job in jobs:
            next(job)
        for job in jobs:
            with pytest.raises(StopIteration):
                next(job)
        final = store.read("observer")
        record(tmp_path, "final.json", final)
        receipt = tmp_path / "claimed.txt"
        first, last = order
        if mode == "plain":
            assert not receipt.exists()
            assert f"{first}=pending" in final["content"] and f"owner={first}" in final["content"]
        else:
            assert receipt.read_text(encoding="utf-8") == last
            assert final["content"] == f"FK27 | A=done | B=done | owner={last}"
    finally:
        if memory:
            memory.close()
