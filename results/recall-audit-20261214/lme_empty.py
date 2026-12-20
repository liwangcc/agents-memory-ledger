"""Recheck pointers on the twelve previously empty abstention cases. Use the existing benchmark DBs only."""
import json
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import lme_ledger as bench
from agents_memory_ledger.core import Memory

OUT = Path(__file__).parent
prior = {r["qid"] for r in map(json.loads, (bench.OUTPUT / "lme-ledger.jsonl").read_text().splitlines())
         if r["qid"].endswith("_abs") and not r["shown"]}
items = [r for r in bench.cases(bench.T / "longmemeval_s_cleaned.json") if r["qid"] in prior]
assert len(items) == len(prior) == 12
assert all((bench.DBROOT / (r["project"] + ".sqlite")).is_file() for r in items)
original = Memory.recall
records = []


def observe(memory, *args, **kwargs):
    assert kwargs["source"] == "explicit"
    response = original(memory, *args, **kwargs)
    assert not response["degraded"] and response["stages"]["judge"] == "ran"
    records.append(dict(project=kwargs["session_id"], full=len(response["fact_ids"]),
                        pointers=len(re.findall(r"(?m)^#(\d+)=", response["block"]))))
    return response


with tempfile.TemporaryDirectory() as tmp:
    with patch.object(bench, "OUTPUT", Path(tmp)), patch.object(Memory, "recall", observe):
        bench.replay(items, Path(sys.argv[1]).resolve())
    replay = list(map(json.loads, (Path(tmp) / "lme-ledger.jsonl").read_text().splitlines()))
for row, item, result in zip(records, items, replay, strict=True):
    assert row["project"] == item["project"] and result["qid"] == item["qid"]
    row["qid"] = result["qid"]
    assert not result["shown"] and row["full"] == 0
assert len(records) == 12
print(records)
(OUT / "lme-empty.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf8")
