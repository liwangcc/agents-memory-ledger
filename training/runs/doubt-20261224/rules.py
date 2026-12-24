"""Which weakly read facts a second look, behind the text before the message, should take back: rules tried on record.py's records.

    python rules.py <sets.json of play.py> <set> <record.jsonl>[+<record.jsonl>] ...       several sets: sets.json set record, sets.json set record, ...

A fact given for the message alone (whole, a sentence, two in a row) and read at less than WEAK there is taken back where it reads under LOW behind that
text. What the text itself brought (after) stays. Right: labelled yes or ctx; wrong: labelled no, or, in an old set, anything not needed. In a session only
what was not given before counts as right."""
import json, math, random, sys
from pathlib import Path


def p(strict, words, closest): return 1 / (1 + math.exp(-(.5502 * strict + .5578 * words + 2.3547 * closest - 2.1772)))


def interval(d, groups, n=2000):
    by = {}
    for x, g in zip(d, groups): by[g] = by.get(g, 0) + x
    v = list(by.values()); rng = random.Random(0); s = sorted(sum(rng.choices(v, k=len(v))) for _ in range(n)); return f"({s[n // 40]:+d} to {s[-n // 40 - 1]:+d})"


def rows(sets, name, path):
    """[(group, kind, how sure alone, how sure behind, its logit alone, its logit behind)] of every fact given; kind: right, wrong, or None where nobody knows."""
    every = {m["id"]: m for s in json.loads(Path(sets).read_text(encoding="utf-8"))[name] for m in s["messages"]}; out = []
    for r in (json.loads(l) for part in path.split("+") for l in Path(part).read_text(encoding="utf-8").splitlines()):
        m = every.get(r["id"])
        if not m or r["degraded"] or m.get("skip"): continue
        behind = {f: (rank, w, s) for f, rank, w, s in r["behind"]}; lab = m.get("labels")
        for f in r["given"]:
            read = [(p(s, w, rank == 0), s) for way, g, rank, w, s in r["alone"] if g == f and way != "after"]; brought = [p(s, w, rank == 0) for way, g, rank, w, s in r["alone"] if g == f and way == "after"]
            kind = ("right" if f in m["right"] else {"no": "wrong"}.get(lab.get(f))) if lab is not None else "right" if f in m["right"] else "wrong"
            sure, logit = max(read, default=(None, None)); b = behind.get(f)
            out.append((m.get("session") or m.get("group") or m["id"], kind, None if brought and max(brought) >= .5 else sure, p(b[2], b[1], b[0] == 0) if b else None, logit, b[2] if b else None, b[0] if b else None, any(way == "after" for way, *_ in r["alone"])))
    return out


def main(*args):
    sets = [(name, rows(file, name, path)) for file, name, path in zip(args[::3], args[1::3], args[2::3])]
    for name, some in sets:
        weak = [x for x in some if x[2] is not None and x[2] < .5 and x[3] is not None]; n = lambda xs: " / ".join(str(sum(x[1] == k for x in xs)) for k in ("right", "wrong", None))
        print(f"{name:10s} given {n(some)} (right / wrong / not known), read behind the text and weak alone {n(weak)}")
    print(f"\n{'':34s}" + "".join(f"{name:>26s}" for name, _ in sets))
    for title, takes in RULES:
        cells = []
        for name, some in sets:
            back = [x for x in some if x[2] is not None and x[3] is not None and takes(*x[2:])]; d = [-(x[1] == "wrong") if x in back else 0 for x in some]
            cells.append(f"-{sum(x[1] == 'right' for x in back)} / -{sum(x[1] == 'wrong' for x in back)} {interval([-(x[1] == 'wrong') for x in back], [x[0] for x in back]) if back else ''} / -{sum(x[1] is None for x in back)}")
        print(f"{title:34s}" + "".join(f"{c:>26s}" for c in cells))


RULES = [(f"alone < {w:.2f}, behind < {l:.2f}", lambda a, b, sa, sb, r, n8, w=w, l=l: a < w and b < l) for w in (.30, .50) for l in (.01, .02, .05, .10)] \
    + [(f"alone < .50, logit behind < {t}", lambda a, b, sa, sb, r, n8, t=t: a < .5 and sb < t) for t in (-8, -6, -5, -4, -3, -2)] \
    + [(f"  < {t}, the text brings one closer", lambda a, b, sa, sb, r, n8, t=t: a < .5 and sb < t and n8) for t in (-6, -5, -4, -3, -2)]
if __name__ == "__main__": main(*sys.argv[1:])
