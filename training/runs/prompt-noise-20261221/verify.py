"""Does the shipped code give what PLAN.md's B5 was judged on, and how long does it take? Counts only.

    verify.py [product.jsonl]    against work/test-push.jsonl
"""
import json
import sys

import confirm
import run
from rules import ways


def main(path=run.HERE / "work/test-product.jsonl"):
    read = lambda p: {r["q"]: r for r in map(json.loads, open(p, encoding="utf-8"))}
    got, product = read(run.HERE / "work/test-push.jsonl"), read(path)
    table, same, ms = {}, 0, {}
    items = [(g, side, kind, m) for g, side, kind, m in run.messages("test", 80) if m in product and kind != "clean"]
    for g, side, kind, m in items:
        w, own = ways(m), g + "/fact"
        three = (confirm.shown(got, w, "whole", None), confirm.shown(got, w, *confirm.RULES["B5 five pairs"]), product[m]["shown"])
        same += set(three[1]) == set(three[2])
        cell = table.setdefault((kind, side), [0, 0, 0, 0])
        for i, shown in enumerate(three):
            cell[i] += own in shown
        cell[3] += 1
        ms.setdefault(kind, []).append(product[m]["ms"])
    print("same facts as B5 on", same, "of", len(items), "messages")
    print("own fact given: today, B5 as judged, shipped code, of")
    for key, cell in sorted(table.items()):
        print(key, cell)
    known = {m for *_, m in items}
    for q, r in product.items():
        if q not in known:
            ms.setdefault(f"pasted {min((3000, 10000, 30000), key=lambda n: abs(n - len(q)))}", []).append(r["ms"])
    for kind, times in ms.items():
        times.sort()
        print(kind, "n", len(times), "ms median", times[len(times) // 2], "p95", times[int(len(times) * .95)], "max", times[-1])


if __name__ == "__main__":
    main(*sys.argv[1:])
