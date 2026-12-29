"""Two recordings of the whole product (play.py by count_pairs.py) set by set: right, wrong, what the first gave and the second does not, the pairs read, the time of each message.
    python product_compare.py <sets.json>[+<sets.json>] <first folder> <second folder> <set>,<set>,...        PYTHONPATH: the folder of replay.py"""
import json, sys
from pathlib import Path

from replay import interval, tell


def lines(p): return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines()]


def main(sets, first, second, names):
    every = {k: v for p in sets.split("+") for k, v in json.loads(Path(p).read_text(encoding="utf-8")).items()}; whole = []
    def told(title, rows, more=""):
        g = [r[0] for r in rows]; f = lambda i, j: f"{sum(r[i] for r in rows)} -> {sum(r[j] for r in rows)} {interval([r[j] - r[i] for r in rows], g)}"; print(f"{title:9s} {len(rows):4d} right {f(1, 3)}, wrong {f(2, 4)}, given by the first alone {sum(r[5] for r in rows)}{more}")
    for s in names.split(","):
        a, b = ({r["id"]: r for r in lines(Path(d, f"{s}.jsonl"))} for d in (first, second)); rows, ratio = [], []
        for m in (m for st in every[s] for m in st["messages"] if not m.get("skip")):
            x, y = a.get(m["id"]), b.get(m["id"])
            if not x or not y or x["degraded"] or y["degraded"]: continue
            rows.append((m.get("group") or m["id"], *tell(m, x["given"]), *tell(m, y["given"]), len(set(x["given"]) - set(y["given"])))); ratio.append(y["ms"] / max(1, x["ms"]))
        pairs = [Path(d, f"{s}.jsonl.pairs.jsonl") for d in (first, second)]; mean = lambda p: sum(sum(r["passes"]) for r in lines(p)) / len(lines(p)); whole += rows
        told(s, rows, (f" | pairs a message {mean(pairs[0]):.2f} -> {mean(pairs[1]):.2f}" if all(p.exists() for p in pairs) else "") + f" | time, median ratio {sorted(ratio)[len(ratio) // 2]:.2f}")
    told("together", whole)


if __name__ == "__main__": main(*sys.argv[1:])
