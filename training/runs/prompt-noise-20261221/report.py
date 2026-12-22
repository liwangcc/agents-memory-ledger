"""What each way of asking gives, from run.py's readings. Counts only, never text.

    report.py <dev|test> <push|asked> [groups]

right: the group's own fact given to the question it answers. wrong: its own fact given to the writer's NO question.
others: facts of other groups given, to either. Rules other than the shipped ones are read off the same readings.
"""
import json
import math
from pathlib import Path
import sys

import run
from rules import ways

sys.path.insert(0, str(run.ROOT / "src/agents_memory_ledger/engine/semantic"))
import importlib.util
spec = importlib.util.spec_from_file_location("judged_recall", run.ROOT / "src/agents_memory_ledger/engine/semantic/judged_recall.py")
judged_recall = importlib.util.module_from_spec(spec)
spec.loader.exec_module(judged_recall)
CUT = .10


def push(reads, cut=CUT, closest_from=None):
    """Best probability of each fact over the queries, laid out as judged_recall.decide does. closest_from: only this
    many of the first queries may give a fact the bonus for being the closest of the store."""
    best = {}
    for n, r in enumerate(reads):
        for f in (r or {"facts": []})["facts"]:
            near = f["rank"] == 0 and (closest_from is None or n < closest_from)
            p = judged_recall.probability(f["s"], f["words"], near)
            if p >= cut and f["ok"] and (f["base"] or r["ask"]):
                best[f["f"]] = max(p, best.get(f["f"], 0))
    cap = max([r["cap"] for r in reads if r], default=5)
    return sorted(best, key=lambda k: -best[k])[:cap]


def asked(reads, shift=0.0):
    best = {}
    for r in filter(None, reads):
        for f in r["facts"]:
            if f["ok"]:
                best[f["f"]] = max(f["s"], best.get(f["f"], -math.inf))
    rule = next((r["rule"] for r in reads if r), (3.0, -2.5))
    order = sorted(best, key=lambda k: -best[k])
    return [k for k in order if best[k] >= rule[1] + shift and best[k] >= best[order[0]] - rule[0]][:5]


def p_value(a, b):
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n) if n else 1.0


def main(which, mode, size=100):
    lines = map(json.loads, (run.HERE / "work" / f"{which}-{mode}.jsonl").read_text(encoding="utf-8").splitlines())
    got = {r["q"]: r for r in lines}
    lay = push if mode == "push" else asked
    odd = sum(set(lay([r["read"]])) != set(r["shown"]) for r in got.values() if r["read"])
    print("queries", len(got), "| layout differs from the product's on", odd)
    items = [(g, side, kind, ways(m)) for g, side, kind, m in run.messages(which, int(size))]
    names = [w for w in items[0][3] if mode == "push" or w in run.ASKED]

    def tally(way, **rule):
        out = {}
        for g, side, kind, w in items:
            shown = lay([got[q]["read"] for q in w[way]], **rule)
            own = g + "/fact" in shown
            out[g, side, kind] = (own, len(shown) - own)
        return out

    def counts(t, kind):
        pick = [(side, v) for (g, side, k), v in t.items() if k == kind or (kind == "noisy" and k != "clean")]
        return (sum(v[0] for s, v in pick if s == "yes"), sum(v[0] for s, v in pick if s == "no"), sum(v[1] for s, v in pick))

    base, kinds, report = tally("whole"), ("clean",) + run.NOISE + ("noisy",), {}
    print("n per cell", {k: sum(1 for x in items if x[1] == "yes" and (x[2] == k or (k == "noisy" and x[2] != "clean"))) for k in kinds})
    print("way | right/wrong/others by", *kinds)
    for way in names:
        t = tally(way)
        change = lambda side: [sum(1 for k in t if k[1] == side and k[2] != "clean" and t[k][0] and not base[k][0]),
                               sum(1 for k in t if k[1] == side and k[2] != "clean" and base[k][0] and not t[k][0])]
        up, down = change("yes"), change("no")
        report[way] = dict(cells={k: counts(t, k) for k in kinds}, right_change=up, right_p=p_value(*up), wrong_change=down,
                           wrong_p=p_value(*down), queries=sum(len(i[3][way]) for i in items) / len(items))
        print(f"{way:34}", *("/".join(map(str, counts(t, k))) for k in kinds), f"| right +{up[0]}/-{up[1]} p={p_value(*up):.4f}",
              f"wrong +{down[0]}/-{down[1]} p={p_value(*down):.4f}", f"queries {report[way]['queries']:.1f}")
    # The same amount given wrongly: each way at the threshold that gives no more wrong and other facts than today
    today = counts(base, "noisy")
    print("noisy messages at a threshold where wrong + others is no more than today's", today[1] + today[2])
    grid = [dict(cut=c / 100) for c in range(5, 96)] if mode == "push" else [dict(shift=s / 4) for s in range(-8, 41)]
    for way in names:
        rule, c = next(((g, c) for g in grid if sum((c := counts(tally(way, **g), "noisy"))[1:]) <= today[1] + today[2]), (None, None))
        report[way]["matched"] = dict(rule=rule, counts=c)
        print(f"{way:34}", rule, c)
    if mode == "push":
        print("pieces without the closest-fact bonus (only the first query keeps it)")
        for way in (w for w in names if "sentences" in w or "+" in w):
            print(f"{way:34}", *("/".join(map(str, counts(tally(way, closest_from=1), k))) for k in kinds))
    ms = sorted(r["ms"] for r in got.values())
    print("ms a query: median", ms[len(ms) // 2], "p95", ms[int(len(ms) * .95)])
    (run.HERE / "work" / f"{which}-{mode}-report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
