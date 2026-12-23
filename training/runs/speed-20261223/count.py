"""What each way of reading shows, by the product's rule (gap 3.0, floor -2.5, five at most), against the reading of 2026-12-20/21.
    python count.py <sets.json> <readings.npz> [readings.npz ...]
A way is a wording and a readout (two words: no and yes; four: No and Yes too), or the mean of several."""
import json, math, random, sys
from pathlib import Path
import numpy as np

GAP, FLOOR = 3.0, -2.5
LME = {}  # LongMemEval's evidence is not kept here: only what the empty ones are shown can be counted elsewhere


def two(z): return z[:, 1] - z[:, 0]
def four(z): return np.logaddexp(z[:, 1], z[:, 3]) - np.logaddexp(z[:, 0], z[:, 2])


def shown(ids, s, gap=GAP, floor=FLOOR):
    order = sorted(range(len(ids)), key=lambda i: (-s[i], str(ids[i])))
    return [ids[i] for i in order if s[i] >= max(s[order[0]] - gap, floor)][:5]


def tally(rows, of):
    """Per question: (evidence shown, all of it shown, others shown); rows without evidence count what is shown."""
    out = []
    for r in rows:
        got = set(of(r)); gold = set(r["gold"]); out.append((bool(got & gold), gold <= got, len(got - gold)) if gold else (None, None, len(got)))
    return out


def line(name, rows, a, base=None):
    asked = [i for i, r in enumerate(rows) if r["gold"]]; none = [i for i, r in enumerate(rows) if not r["gold"]]
    text = f"{name:34s} hit {sum(a[i][0] for i in asked):5d}/{len(asked)} all {sum(a[i][1] for i in asked):5d} others {sum(a[i][2] for i in asked):5d} | no evidence {len(none)}: shown {sum(a[i][2] for i in none):5d}"
    if base:
        win, lose = (sum(x[i][0] and not y[i][0] for i in asked) for x, y in ((a, base), (base, a))); n = win + lose
        p = min(1, 2 * sum(math.comb(n, i) for i in range(min(win, lose) + 1)) / 2 ** n)
        stores = {}
        for i, r in enumerate(rows): stores.setdefault(r["store"], []).append(a[i][2] - base[i][2])
        rng = random.Random(0); keys = list(stores); boot = sorted(sum(sum(stores[k]) for k in rng.choices(keys, k=len(keys))) for _ in range(2000))
        text += f" | hits +{win} -{lose} p {p:.3f}, all {sum(a[i][1] for i in asked) - sum(base[i][1] for i in asked):+d}, noise {sum(map(sum, stores.values())):+d} ({boot[50]:+d} to {boot[1949]:+d})"
    print(text)


if __name__ == "__main__":
    sets = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")); read = {}
    for p in sys.argv[2:]: read |= dict(np.load(p))
    words = list(dict.fromkeys(k.split("|", 1)[0] for k in read))
    for name in ("locomo", "long"):
        for part, keep in (("", lambda s: True), *((("zh", lambda s: s.startswith("zh")), ("en", lambda s: s.startswith("en"))) if name == "long" else ())):
            rows = [dict(q, store=s["store"]) for s in sets[name] if keep(s["store"]) for q in s["questions"]]
            rows = [r for r in rows if all(f"{w}|{r['key']}" in read for w in words)]
            if not rows: continue
            print(f"== {name} {part} {len(rows)} questions"); base = tally(rows, lambda r: shown(r["ids"], r["was"])); line("as it was read then", rows, base)
            ways = {f"{w} {f.__name__}": (lambda r, w=w, f=f: f(read[f"{w}|{r['key']}"])) for w in words for f in (two, four)}
            for a in range(len(words)):
                for b in range(a + 1, len(words)): ways[f"{words[a]} + {words[b]}"] = lambda r, x=words[a], y=words[b]: (two(read[f"{x}|{r['key']}"]) + two(read[f"{y}|{r['key']}"])) / 2
            first = None
            for w, f in ways.items():
                t = tally(rows, lambda r: shown(r["ids"], f(r))); line(w, rows, t, first or base); first = first or t
