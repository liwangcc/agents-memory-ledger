"""Whether two checkouts give the same facts for the same messages, over hop.py's recordings; and LoCoMo's evidence hits. Counts only.
    python same.py <before.jsonl> <after.jsonl>
    python same.py hits <recorded.jsonl>"""
import json, sys
from pathlib import Path


def load(p): return {r["id"]: r for r in map(json.loads, Path(p).read_text(encoding="utf-8").splitlines()) if not r["degraded"]}


def same(before, after):
    a, b = load(before), load(after); both = [i for i in a if i in b]; right = lambda r: len(set(r["shown"]) & set(r["yes"])); d = [i for i in both if set(a[i]["shown"]) != set(b[i]["shown"])]
    print(f"{Path(after).stem}: {len(both)} messages in both ({len(a)} and {len(b)}); the same facts for {len(both) - len(d)}, in the same order for {sum(a[i]['shown'] == b[i]['shown'] for i in both)}; right {sum(right(a[i]) for i in both)} -> {sum(right(b[i]) for i in both)}, wrong {sum(len(a[i]['shown']) - right(a[i]) for i in both)} -> {sum(len(b[i]['shown']) - right(b[i]) for i in both)}")
    for i in d: gone, new = [[f for f in x if f not in y] for x, y in ((a[i]["shown"], b[i]["shown"]), (b[i]["shown"], a[i]["shown"]))]; print("   ", i, "gone", [("right" if f in a[i]["yes"] else "wrong") for f in gone], "new", [("right" if f in a[i]["yes"] else "wrong") for f in new])


def hits(path):
    rows = list(load(path).values()); asked = [r for r in rows if r["yes"]]; shown = [(r["shown"][:5], set(r["yes"])) for r in asked]; other = [r for r in rows if not r["yes"]]
    print(f"{Path(path).stem}: {len(rows)} questions, {len(asked)} with evidence: hit {sum(bool(set(s) & y) for s, y in shown)}, the first one is evidence {sum(bool(s) and s[0] in y for s, y in shown)}, other facts {sum(f not in y for s, y in shown for f in s)}; nothing given {sum(not s for s, _ in shown)} | without evidence {len(other)}: nothing given {sum(not r['shown'] for r in other)}, facts given {sum(len(r['shown'][:5]) for r in other)}")


if __name__ == "__main__": hits(*sys.argv[2:]) if sys.argv[1] == "hits" else same(*sys.argv[1:])
