"""Reviewed December recall pairs. Keep the writer's slots stable across label changes."""

import json
import re
import sys
from collections import Counter

from scenario_data import plain
from scenario_fit import B2
from scenario_keywords import ROOT, SOURCE, load, require
from task_recall import norm, obj, sha
from v4_data import file_sha

sys.path.insert(0, str(SOURCE / "engine/semantic"))
import judged_recall

NAME = "new-20261218"
HERE = ROOT / "training/recall" / NAME
SEALED = HERE / "sealed"
PRIOR = B2 / "selection-lock-4060-20261218.json"
PRIOR_SHA = "ab428468a7ce95a408829f63384acfcf264551cd7898b2467b76a40e4ca386b0"
FILES = {"gpt.jsonl": ("G", 1, 1), "qwen.jsonl": ("Q", 1, 1), "gpt-2.jsonl": ("G", 101, 4)}
QUOTA = {"plain": 30, "conditional": 20, "general": 20, "term": 15, "twohop": 15}


def prior():
    require(file_sha(PRIOR) == PRIOR_SHA, "B2 registration changed")
    return load(PRIOR)


def drafts(folder=HERE):
    inputs, groups = {}, []
    for name, (prefix, first, scale) in FILES.items():
        # Git stores LF. One draft also has CRLF separators in the original working copy.
        raw = (folder / name).read_bytes().replace(b"\r\n", b"\n")
        inputs[name] = sha(raw)
        rows = [json.loads(line, object_pairs_hook=obj) for line in raw.splitlines()]
        require(
            [r["id"] for r in rows] == [f"{prefix}{n:03}" for n in range(first, first + scale * 100)]
            and Counter(r["kind"] for r in rows) == {k: v * scale for k, v in QUOTA.items()},
            f"wrong ID or kind inventory in {name}",
        )
        for r in rows:
            fields = {"yes", "fact"} | ({"bridge", "other"} if r["kind"] == "twohop" else {"no"})
            require(
                set(r) == fields | {"id", "kind", "family"} and re.fullmatch("[a-z0-9-]+", r["family"]),
                f"bad fields or family in {r['id']}",
            )
            for field in fields:
                text = r[field]
                require(
                    plain(text) and (4 <= len(text) <= 180 if field in ("yes", "no") else 6 <= len(text) <= 200),
                    f"bad text {r['id']}/{field}",
                )
        groups.extend(rows)
    raw = (folder / "decisions.json").read_bytes().replace(b"\r\n", b"\n")
    inputs["decisions.json"] = sha(raw)
    decision = json.loads(raw, object_pairs_hook=obj)
    require(decision["files"] == list(FILES) and decision["everything_else"] == "as written", "wrong decision scope")
    flips = decision["flip_no_to_yes"]
    require(
        len(flips) == len(set(flips))
        and set(flips) <= {r["id"] + "/no" for r in groups if "no" in r}
        and set(flips).isdisjoint(decision["kept_as_written_after_checker_dropped"]),
        "invalid flip",
    )
    return groups, set(flips), inputs


def second(r):
    return judged_recall.two_hop_query(r["yes"], [{"content": r["bridge"]}])


def slots(r, flips):
    if r["kind"] == "twohop":
        query = second(r)
        yield "bridge", r["yes"], r["bridge"], 1
        yield "fact", query, r["fact"], 1
        yield "other", query, r["other"], 0
    else:
        yield "yes", r["yes"], r["fact"], 1
        yield "no", r["no"], r["fact"], int(r["id"] + "/no" in flips)


def parts(r):
    for field in ("yes", "no", "bridge", "fact", "other"):
        if field in r:
            yield field, r[field]
    if r["kind"] == "twohop":
        yield "second", second(r)


def project(rows, flips, blocked):
    require(set(blocked) <= {r["id"] for r in rows}, "unknown quarantine ID")
    pairs, seen = [], set()
    for r in rows:
        if r["id"] in blocked:
            continue
        family = r["family"]
        split = "dev" if int(sha(family.encode()), 16) % 10 == 0 else "train"
        for slot, q, doc, y in slots(r, flips):
            key = "/".join((NAME, r["id"], slot))
            identity = norm(q), norm(doc)
            require(identity not in seen, f"duplicate or conflicting pair {key}")
            seen.add(identity)
            pairs.append({"key": key, "kind": r["kind"], "family": family, "q": q, "doc": doc, "y": y, "split": split})
    return pairs
