"""How many lookups and facts a turn is worth, over whole turns (acts_long.py) played without a limit: what each limit would have left.

    PLAY_ACTS=99 PLAY_MOST=99 python play_acts.py run ... work/long-<set>.jsonl        then
    python long.py <sets.json> <set> <record> <long-<set>.jsonl>

A step beyond a limit is not looked up, and what comes before it does not depend on it: the record of a run without limits holds every other."""
import json, re, sys
from collections import Counter
from pathlib import Path
from play_acts import calls
from rules import interval, load

CHANGES = re.compile("edit|write|patch|create", re.I)


def left(row, steps, acts, changes, most):
    out, n = [], {True: changes, False: acts}
    for (tool, some, ms), c in zip(row["acted"], steps):
        kind = bool(CHANGES.search(tool))
        if ms <= 1 or n[kind] <= 0 or len(out) >= most: continue  # ms: a step that only looks was not looked up
        n[kind] -= 1; out += some[:most - len(out)]
    return out


def main(sets, name, record, long):
    ms = {m["id"]: m for s in json.loads(Path(sets).read_text(encoding="utf-8"))[name] for m in s["messages"]}; rec = load(record); did = {r["id"]: calls(r) for r in map(json.loads, Path(long).read_text(encoding="utf-8").splitlines())}
    ids = [i for i in ms if i in rec and i in did]; n = [len(did[i]) for i in ids]; looked = [sum(x[2] > 1 for x in rec[i]["acted"]) for i in ids]; g = [ms[i].get("group") or i for i in ids]
    print(f"{name}: {len(ids)} turns, {sum(n)} steps ({sorted(n)[len(n) // 2]} in the middle, {max(n)} at most), {sum(looked)} looked up; needed {sum(len(ms[i]['right']) for i in ids)}, given for the message {sum(f in ms[i]['right'] for i in ids for f in rec[i]['given'])}")
    kind = lambda i, f: "right" if f in ms[i]["right"] else (ms[i].get("labels") or {}).get(f) or "nobody knows"
    for acts, changes, most in ((1, 1, 2), (2, 2, 2), (3, 3, 2), (3, 3, 3), (3, 6, 2), (6, 6, 2), (6, 6, 3), (6, 6, 4), (99, 99, 2), (99, 99, 3), (99, 99, 99)):
        got = {i: left(rec[i], did[i], acts, changes, most) for i in ids}; c = Counter(kind(i, f) for i in ids for f in got[i]); right = [sum(f in ms[i]["right"] for f in got[i]) for i in ids]
        print(f"  {acts} lookups, {changes} for changes, {most} facts: right {sum(right):+d} {interval(right, g)}, " + ", ".join(f"{k} {v}" for k, v in c.most_common() if k != "right"))
    at = Counter((min(k, 11) + 1, kind(i, f) == "right") for i in ids for k, (_, some, _) in enumerate(rec[i]["acted"]) for f in some); print("  by step, right / other:", ", ".join(f"{k}: {at[(k, True)]}/{at[(k, False)]}" for k in range(1, 13)))
    tools = Counter((tool, kind(i, f) == "right") for i in ids for tool, some, _ in rec[i]["acted"] for f in some); print("  by tool, right / other:", ", ".join(f"{t}: {tools[(t, True)]}/{tools[(t, False)]}" for t in sorted({t for t, _ in tools})))


if __name__ == "__main__": main(*sys.argv[1:])
