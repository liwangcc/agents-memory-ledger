"""After the user's review of the 12 pairs every labeler disagreed on with the adjudicated label (2026-12-18).

    python recheck.py <memory dir>    # writes user-review.json (ids only) and summary-without-disputed.json

user-review.json: per pair the adjudicated label and the user's. A pair the user labels differently is disputed:
dropped from the pilot's rates here, and its question listed as bad for R-A1/R-A2 (both already used: labels are
never edited, a column without them is reported instead)."""
import json
import sys
from pathlib import Path

from pilot import HERE, RUNS, parse, summarize

ORDER = ["p016", "p059", "p072", "p074", "p077", "p080", "p082", "p114", "p121", "p124", "p151", "p153"]
# the user's verdicts, in the sheet's order; p151 went UNCERTAIN -> YES under labeling-standard-addendum-20261218
USER = "YES NO NO NO NO YES YES YES NO YES YES YES".split()


def main(memory):
    folder = Path(memory) / "labeler-pilot"
    pairs = {p["pair"]: p for p in json.loads((folder / "pairs.json").read_text(encoding="utf-8"))}
    gold = lambda p: "YES" if p["group"].startswith("pos") else "NO"
    review = {k: dict(set=pairs[k]["set"], qid=pairs[k]["qid"], fid=pairs[k]["fid"], group=pairs[k]["group"],
                      adjudicated=gold(pairs[k]), user=v) for k, v in zip(ORDER, USER, strict=True)}
    (HERE / "user-review.json").write_text(json.dumps(review, indent=1), encoding="utf-8")
    disputed = {k for k, r in review.items() if r["user"] != r["adjudicated"]}
    kept = [p for k, p in pairs.items() if k not in disputed]
    out = dict(disputed=sorted(disputed), runs={})
    for who, (answers_file, _, label) in RUNS.items():
        answers = list(map(json.loads, (folder / answers_file).read_text(encoding="utf-8").splitlines()))
        s = summarize(kept, [a for a in answers if a["pair"] not in disputed], label)
        verdict_a = {a["pair"]: parse(a["reply"])[0] for a in answers if a["order"] == "A"}
        s["matches_user_on_12"] = sum(verdict_a[k] == r["user"] for k, r in review.items())
        out["runs"][who] = {k: s[k] for k in ("groups", "auc", "reading", "matches_user_on_12")}
    (HERE / "summary-without-disputed.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for who, s in out["runs"].items():
        g = s["groups"]
        print(f"{who:<14} plain yes {g['pos_plain']['yes']}/{g['pos_plain']['n']}  decoy no {g['decoy']['no']}/"
              f"{g['decoy']['n']}  auc {s['auc']}  {s['reading']}  matches user on 12: {s['matches_user_on_12']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
