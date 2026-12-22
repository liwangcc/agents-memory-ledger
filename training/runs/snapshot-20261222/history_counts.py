"""history_counts.py <memory_store.db>: of the rewrites in a real store, how many tell the change instead of the state, by the
agent that wrote them. Opens the file read-only and prints counts, never text."""
import collections, sqlite3, sys
from pathlib import Path
from score import STORY
def counts(path):
    db = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True); db.row_factory = sqlite3.Row
    out = collections.defaultdict(collections.Counter)
    for row in db.execute("SELECT v.content now, v.status, v.src_platform who, p.content was FROM fact_versions v JOIN fact_versions p "
                          "ON p.fact_id = v.fact_id AND p.seq = (SELECT MAX(seq) FROM fact_versions q WHERE q.fact_id = v.fact_id "
                          "AND q.seq < v.seq) WHERE v.content != p.content"):
        told = any(row["now"][m.start():m.end() + 2] not in row["was"] for m in STORY.finditer(row["now"]))
        for who in (row["who"] or "?", "all"):
            c = out[who]; c["rewrites"] += 1; c["tell the change"] += told; c["longer"] += len(row["now"]) > len(row["was"]); c["chars"] += len(row["now"]) - len(row["was"])
            if row["status"] == "current": c["current"] += 1; c["current, tell it"] += told
    db.close(); return out
if __name__ == "__main__":
    for who, c in sorted(counts(sys.argv[1]).items(), key=lambda x: -x[1]["rewrites"]):
        print(f"{who:14} rewrites {c['rewrites']:4} | tell the change {c['tell the change']:4} ({c['tell the change'] / c['rewrites']:.0%}) | now current "
              f"{c['current']:3}, of these {c['current, tell it']:3} | longer {c['longer']:3}, mean {c['chars'] / c['rewrites']:+.0f} chars")
