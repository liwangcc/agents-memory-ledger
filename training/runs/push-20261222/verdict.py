"""The lines of PLAN-2.md over work/accept-<set>.jsonl.   verdict.py <old|final> <keeper dir>    A right fact is one the question
needs, a wrong one any other shown but the unsure; an empty question misfires when it gets any that is not unsure."""
import collections, json, random, sys
from pathlib import Path
H = Path(__file__).resolve().parent
def labels(which, keeper):
    out = {}
    for n in (1, 2) if which == "old" else (3, 4):
        for w in json.loads((Path(keeper) / f"recall-acceptance-{n}/R-A{n}.json").read_text(encoding="utf-8"))["workspaces"]:
            for q in w["queries"]: out[f"R-A{n}/{w['workspace']}/{q['id']}"] = dict(yes=set(q.get("yes") or []), unsure=set(q.get("unsure") or []), cat=q["cat"])
    return out
def interval(d, n=10000):
    rng = random.Random(0); d = list(d); draws = sorted(sum(rng.choices(d, k=len(d))) for _ in range(n)); return draws[n // 40], draws[-n // 40 - 1]
def main(which, keeper):
    gold = labels(which, keeper); rows = [json.loads(l) for l in (H / f"work/accept-{which}.jsonl").read_text(encoding="utf-8").splitlines()]; arms = list(dict.fromkeys(r["arm"] for r in rows)); got = {(r["arm"], r["id"], r["form"]): set(r["shown"][:5]) for r in rows}; forms = list(dict.fromkeys(r["form"] for r in rows)); sets = sorted({i[:4] for i in gold}); assert len(got) == len(rows) == 2 * len(gold) * len(forms)
    right = lambda a, i, f: len(got[a, i, f] & gold[i]["yes"]); wrong = lambda a, i, f: len(got[a, i, f] - gold[i]["yes"] - gold[i]["unsure"]); hit = lambda a, i, f: int(right(a, i, f) > 0); fired = lambda a, i, f: int(gold[i]["cat"] == "E" and wrong(a, i, f) > 0)
    def both(count, ids, fs): return [sum(count(a, i, f) for i in ids for f in fs) for a in arms]
    def gain(count, ids, fs): return interval(sum(count(arms[1], i, f) - count(arms[0], i, f) for f in fs) for i in ids)
    for s in sets:
        ids = [i for i in gold if i.startswith(s)]; print(s, len(ids), "questions,", sum(len(gold[i]["yes"]) for i in ids), "right facts")
        for f in forms: print(f"  {f:18}", *(f"{name} {'->'.join(map(str, both(c, ids, [f])))}" for name, c in (("right", right), ("questions hit", hit), ("wrong", wrong), ("misfired", fired))), sep="  ")
    a, b = sets; A, B = ([i for i in gold if i.startswith(s)] for s in sets); every, long = A + B, [f for f in forms if f != "alone"]
    r1, c1 = both(right, B, ["alone"]), gain(right, B, ["alone"]); r2, c2, w2 = both(right, every, long), gain(right, every, long), both(wrong, every, long); h3, w3, e3 = both(hit, A, ["alone"]), both(wrong, every, ["alone"]), both(fired, every, ["alone"])
    print(f"1 long facts, {b} alone: right {r1}, 95% {c1}:", "PASS" if r1[1] >= r1[0] - 2 else "FAIL"); print(f"2 long messages: right {r2}, 95% {c2}; wrong {w2}:", "PASS" if c2[0] > 0 and w2[1] <= w2[0] else "FAIL")
    print(f"3 short facts, {a} alone: questions hit {h3}; both alone: wrong {w3}, empty ones misfired {e3}:", "PASS" if h3[1] >= h3[0] - 3 and w3[1] <= w3[0] and e3[1] <= e3[0] + 1 else "FAIL"); ms = {x: sorted(r["ms"] for r in rows if r["arm"] == x) for x in arms}; print("ms median, p95", {x: (v[len(v) // 2], v[int(len(v) * .95)]) for x, v in ms.items()})
if __name__ == "__main__": main(*sys.argv[1:])
