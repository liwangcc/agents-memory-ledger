"""Reconcile the 2026-12-13 freeze into an opt-in, pair-level judge training overlay."""
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path

from task_recall import ENCODED as BEFORE

HERE = Path(__file__).resolve().parent
VOTES = HERE / "recall/audit-20261213/reconciliation/all_votes.jsonl"
PLAN = HERE / "recall/task-v2/history-20261214.json"
PLAN_SHA = "ef6d454c9bd1b4da0fb8ad8fb10e35bedaeb65f0c6d69e4b113efdfdb3326d7a"
VOTES_SHA = "3b638eb5651bab6f331e027d0bc20e9e6e61ba9562c7baad9f9538106f39a3ca"
# The historical plan records its original input. Its decisions only touch lib_* pairs.
PLAN_BEFORE = {"train": "6c151af2669dc6bf104b948954c37a1fdf9097730d9dfdafee41e54466738fad",
               "dev": "57c8049f7741799789c5ff4ceb4db1f44c288aa86e1dae542b5f5dd573663607"}
AFTER = {"train": "701b16dbf9f416818c6730b86e1e76b87fe126a0dfabff731f4c1da13268acc3",
         "dev": BEFORE["dev"]}


def decide(original, votes):
    """Return None for exclusion. A single contrary vote never changes a label."""
    if original not in ("YES", "NO") or set(votes) != {"gpt", "claude", "gemini"}:
        raise ValueError("Invalid vote schema")
    v = Counter(votes.values())
    if set(v) - {"YES", "NO", "UNCERTAIN"}:
        raise ValueError("Unknown vote")
    if v["UNCERTAIN"] == 3 or (original == "NO" and v["YES"] == 2 and v["NO"] == 1):
        return None
    if v["YES"] == 3 or (original == "NO" and v["YES"] == 2 and v["UNCERTAIN"] == 1):
        return "YES"
    if v["NO"] == 3:
        return "NO"
    return original


def build():
    raw = VOTES.read_bytes()
    if hashlib.sha256(raw).hexdigest() != VOTES_SHA:
        raise ValueError("Unexpected three-way vote file")
    changes = {}
    ids = set()
    for r in map(json.loads, raw.splitlines()):
        key = r["pair_id"]
        if key in ids:
            raise ValueError("Repeated ID")
        ids.add(key)
        label = decide(r["original"], r["votes"])
        if label != r["original"]:
            changes[key] = dict(original=r["original"], action=label or "DROP", bucket=r["bucket"])
    counts = Counter((c["original"], c["action"]) for c in changes.values())
    if len(ids) != 23304 or counts != {("NO", "YES"): 67, ("YES", "NO"): 3,
                                      ("NO", "DROP"): 24, ("YES", "DROP"): 1}:
        raise ValueError("Unexpected vote breakdown")
    return dict(version="20261214", votes_sha256=VOTES_SHA, before=PLAN_BEFORE, changes=changes)


def apply_review(data, source):
    from v4_data import row_hashes

    raw = PLAN.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLAN_SHA:
        raise ValueError("Unexpected history review file")
    if source["encoded_rows_sha256"] != BEFORE or source["truncated"]["judge"]:
        raise ValueError("Expected the unchanged reviewed task-v2 data before applying history decisions")
    plan = json.loads(raw)
    pending = plan["changes"].copy()
    kept = []
    for row in data:
        change = pending.pop(row.key, None)
        if change is not None:
            if row.dev or row.task != "judge" or not row.key.startswith("lib_"):
                raise ValueError(f"Review is training history only: {row.key}")
            if row.target != int(change["original"] == "YES"):
                raise ValueError(f"Old target mismatch: {row.key}")
            if change["action"] == "DROP":
                continue
            row = replace(row, target=int(change["action"] == "YES"))
        kept.append(row)
    counts = {"train": {"judge": sum(not r.dev for r in kept)}, "dev": {"judge": sum(r.dev for r in kept)}}
    labels = Counter(r.target for r in kept if not r.dev and r.key.startswith("lib_"))
    if pending or labels != {1: 846, 0: 22433} or counts != {"train": {"judge": 26551}, "dev": {"judge": 2932}}:
        raise ValueError("Incorrect reviewed counts or missing pair IDs")
    encoded = row_hashes(kept)
    if encoded != AFTER:
        raise ValueError("Review changed dev or differs from the checked train rows")
    receipt = dict(plan, before=BEFORE, plan_sha256=PLAN_SHA,
                   module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   history_train=dict(yes=labels[1], no=labels[0]), dropped=25, added_yes=67, removed_yes=3)
    source.update(history_review=receipt, counts=counts, encoded_rows_sha256=encoded,
                  split_sha256=hashlib.sha256("\n".join(f"{r.key}:{int(r.dev)}" for r in kept).encode()).hexdigest())
    return kept, source


if __name__ == "__main__":
    serialized = (json.dumps(build(), ensure_ascii=False, indent=2) + "\n").encode()
    if PLAN.exists() and PLAN.read_bytes() != serialized:
        raise ValueError("Existing history plan differs")
    if not PLAN.exists():
        with PLAN.open("xb") as f:
            f.write(serialized)
    print(hashlib.sha256(serialized).hexdigest(), PLAN.name)
