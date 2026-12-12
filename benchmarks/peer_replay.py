"""Offline capped backfill from saved results, without consulting gold."""

import json
import tempfile
from pathlib import Path

from locomo_local import prepare


def read(mode):
    return json.loads(Path(f"results/locomo-dated-0-{mode}.json").read_bytes())["rows"]


data = json.loads((Path(tempfile.gettempdir()) / "aml-locomo10.json").read_bytes())
valid = {f["id"] for f in prepare(data[0])["facts"]}
for mode in ("pointers", "densefill", "adjacent", "onefts"):
    rows = read("ledger")
    for row, other in zip(rows, read("bge"), strict=True):
        assert row["qid"] == other["qid"]
        more = row["pointers"] if mode == "pointers" else other["shown"]
        if mode == "adjacent":
            more = []
            for item in row["shown"]:
                session, turn = item.split(":")
                for offset in (1, -1):
                    neighbor = f"{session}:{int(turn) + offset}"
                    if neighbor in valid and neighbor not in row["shown"]:
                        more.append(neighbor)
            more = more[:2]
        if mode == "onefts":
            ranked = read("fts")[int(row["qid"])]["shown"]
            more = [i for i in ranked if i not in row["shown"]][:1]
        row["shown"] = list(dict.fromkeys(row["shown"] + more))[:5]
        row["ms"] = 0  # offline replay, no timing
    Path(f"results/locomo-dated-0-{mode}.json").write_text(json.dumps(dict(mode=mode, rows=rows), indent=1))
