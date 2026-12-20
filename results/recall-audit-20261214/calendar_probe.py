"""Change just the capitalization check on clear English date spans inside a temporary benchmark."""
import calendar
import json
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from agents_memory_ledger import config
from agents_memory_ledger.core import Memory
from agents_memory_ledger.engine.holographic import retrieval
from locomo_local import prepare
from shared_reader import source

MONTH = "(?:" + "|".join(calendar.month_name[1:]) + ")"
DAY = r"(?:[12]?[0-9]|3[01])(?:st|nd|rd|th)?"
YEAR = r"(?:19|20)\d\d"
DATE = re.compile(rf"\b(?:{DAY}\s+{MONTH}(?:,?\s*{YEAR})?|{MONTH}\s+(?:{DAY}(?:,?\s*{YEAR})?|{YEAR}))\b", re.I)
original = retrieval._inner_names


def date_names(text):
    return original(DATE.sub(lambda m: m[0].lower(), text))


def inspect(sample, rows, root):
    fixture = prepare(sample)
    settings = config.engine_settings(config.load(root, {}))
    settings.update(semantic_enabled=False, semantic_judge=True)
    memory = Memory(root, settings, mapped_facts=False)
    result = {}
    try:
        facts = {}
        for f in fixture["facts"]:
            r = memory.call("fact_store", dict(action="add", origin="said", title=f["id"],
                                               content=f["content"], keywords=[]))
            assert r["status"] == "added"
            facts[f["id"]] = dict(fact_id=r["fact_id"], content=f["content"], tags="keywords: " + f["id"])
        provider = memory.provider
        for q, row in zip(fixture["queries"], rows, strict=True):
            text = q["text"]
            assert row["qid"] == q["id"]
            if original(text) == date_names(text):
                continue
            newly_allowed = []
            for fid, _, _, _, eligible in row["docs"]:
                fact = facts[fid]
                before = provider._recallable(fact) and provider._retriever.names_fit(text, fact)
                assert bool(eligible) == bool(before)
                with patch.object(retrieval, "_inner_names", date_names):
                    after = provider._recallable(fact) and provider._retriever.names_fit(text, fact)
                assert not before or after
                if after and not before:
                    newly_allowed.append(fid)
            result[q["id"]] = newly_allowed
        return result
    finally:
        memory.close()


if __name__ == "__main__":
    assert date_names("Did May call in May 2023?") == ["May"]
    assert date_names("Did June or April call on 2 May, 2023?") == ["June", "April"]
    assert date_names("Where did Mary go on May 1st?") == ["Mary"]
    samples = source(sys.argv[1])
    directory = Path(sys.argv[2])
    for index, sample in enumerate(samples):
        rows = json.loads((directory / f"inputs-{index}.json").read_bytes())
        with tempfile.TemporaryDirectory() as folder:
            allowed = inspect(sample, rows, Path(folder))
        print(index, len(allowed), flush=True)
        (directory / f"dates-{index}.json").write_text(json.dumps(allowed), encoding="utf8")
