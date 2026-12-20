"""Rebuild all LoCoMo tables from the compact receipts. No model loads or API requests."""
import gzip
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
if __name__ == "__main__":
    dataset = Path(sys.argv[1]).resolve()
    groups = [[] for _ in range(10)]
    dates = [{} for _ in range(10)]
    with gzip.open(here / "depth-rows.jsonl.gz", "rt", encoding="utf8") as stream:
        for line in stream:
            r = json.loads(line)
            i = r["i"]
            assert str(len(groups[i])) == r["qid"] == r["inputs"]["qid"]
            groups[i].append(r["inputs"])
            if r["changed_names"]:
                dates[i][r["qid"]] = r["changed_names"]
    assert sum(map(len, groups)) == 1986
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(["src", "benchmarks", "training"])}
    with tempfile.TemporaryDirectory() as tmp:
        for i, rows in enumerate(groups):
            for key, data in (("inputs", rows), ("scores", rows), ("dates", dates[i])):
                (Path(tmp) / f"{key}-{i}.json").write_text(json.dumps(data), encoding="utf8")
        for script in ("reader.py", "depth_report.py"):
            subprocess.run([sys.executable, "-B", str(here / script), str(dataset), tmp],
                           check=True, cwd=here.parents[1], env=env)
