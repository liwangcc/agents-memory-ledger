"""Confirm the failed input-hash check was repaired without changing any experimental choices."""
from hashlib import sha256
from challenge import DEST, HERE, LOCK, ROOT, file_sha, load, require, sources

initial = DEST / "frozen.json"
require(file_sha(initial) == "9f4b25f056a6aef6b912ff1a95a44468222d5f3dc2bce6e35a6b147a9d836911", "initial drift")
before, after = load(initial), load(LOCK)
require(after["sources"] == sources(), "current sources")
before.pop("utc")
after.pop("utc")
for name, old, new in [
    ("challenge.py", "LOCK = DEST / \"frozen.json\"", "LOCK = DEST / \"verified.json\""),
    ("replay.py", "4c9bbd30c73efded1d2504279ae7cdf780c0f9a04ba17c6ea1d343898ebc4a9c",
     file_sha(ROOT / "results/recall-candidates-20261218/fixtures.json")),
]:
    path = HERE / name
    key = path.relative_to(ROOT).as_posix()
    first = HERE / "initial" / name
    historical = first.read_bytes().replace(old.encode(), new.encode())
    require(before["sources"].pop(key) == file_sha(first) and after["sources"].pop(key) == sha256(historical).hexdigest(),
            "manifest mismatch")
    require(first.read_bytes().count(old.encode()) == 1, "unexpected edits")
require(before == after, "freeze changed")
print("SAME POLICY", file_sha(LOCK))
