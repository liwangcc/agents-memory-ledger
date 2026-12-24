"""How far under the best reading each place may lie, never more than the 3.0 of now: what it costs and saves.
    python tighten.py <folder with sets.json dense.json picks.npz picks.json extra.json read-*-wide.npz small-*.jsonl>
Readings: INT8 2B, one pass, everything both rounds of a search read (../speed-20261223). LoCoMo is public, the long dialogues are GPT's,
the small stores are both thinned to 42 and 100 facts, searched through the product. A rule is the room of places 2 to 5 under the best
reading b: a number, or (gap, wider, step), the form of the branch wide-gap-follows-best, under a ceiling of 3.0. Rules are picked on every
other store and read on the rest, then the other way round. Counts only, no text."""
import itertools, json, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rounds

FLOOR, CEILING, NOW = -2.5, 3.0, (3.0, 3.0, 3.0, 3.0)


def pools(folder):
    """{set: (stores, asked, evidence count, the five best readings [n, 5], whether each is evidence [n, 5])}: what both rounds read."""
    f = Path(folder); out = {}
    for name, rows in rounds.load(f / "sets.json", f / "dense.json", f / "picks.npz", f / "picks.json", [f / "read-locomo-wide.npz", f / "read-long-wide.npz"]).items():
        for r in rows: out.setdefault(name if name == "locomo" else f"long {r['store'][:2]}", []).append((r["store"], r["gold"], {i: r["known"][i] for i in [*r["pool"], *r["widen"]] if i in r["known"]}))
    for p in sorted(f.glob("small-*.jsonl")):
        for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()):
            if not r["degraded"]: out.setdefault(p.stem, []).append((r["store"].split("/")[0], set(r["yes"]), r["read"]))
    for name, rows in out.items():
        best = [sorted(read, key=lambda i: (-read[i], i))[:5] for _, _, read in rows]
        S = np.array([[r[2][i] for i in b] + [-99.0] * (5 - len(b)) for r, b in zip(rows, best)]); G = np.array([[i in r[1] for i in b] + [False] * (5 - len(b)) for r, b in zip(rows, best)])
        out[name] = np.array([str(r[0]) for r in rows]), np.array([len(r[1]) for r in rows]), S, G
    return out


def room(rule, best):
    """[n, 4]: how far under the best reading places 2 to 5 may lie"""
    if len(rule) == 4: return np.broadcast_to(np.array(rule), (len(best), 4))
    if len(rule) == 2: return np.minimum(CEILING, np.c_[np.full((len(best), 3), CEILING), rule[0] + rule[1] * best])  # the fifth place alone
    gap, wider, step, *ceiling = rule
    return np.minimum(ceiling[0] if ceiling else CEILING, gap + wider * (best[:, None] - 4) - step * (np.arange(1, 5) - 1.5))


def count(a, rule):
    """per question: a piece of evidence shown, all of it, other facts shown"""
    _, wanted, S, G = a; least = np.maximum(np.c_[np.full(len(S), -np.inf), S[:, :1] - room(rule, S[:, 0])], FLOOR)
    give = np.logical_and.accumulate(S >= least, 1); good = give & G
    return good.any(1), (wanted > 0) & (good.sum(1) >= wanted), (give & ~G).sum(1)


def sign(win, lose): n = win + lose; return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(win, lose) + 1)) / 2 ** n)


def part(a, keep): return tuple(x[keep] for x in a)


def compare(title, a, rule):
    x, y = count(a, rule), count(a, NOW); keys, at = np.unique(a[0], return_inverse=True); by = np.bincount(at, weights=x[2] - y[2])
    boot = np.sort(by[np.random.default_rng(0).integers(0, len(by), (4000, len(by)))].sum(1)); was = y[2].sum()
    flips = [f"{y[i].sum()} +{(w := int((x[i] & ~y[i]).sum()))} -{(l := int((y[i] & ~x[i]).sum()))} (p {sign(w, l):.2f})" for i in (0, 1)]
    print(f"{title:26s} {len(a[0])} questions, {(a[1] > 0).sum()} with evidence | hit {flips[0]} | all of it {flips[1]} | other facts {was} {by.sum():+.0f} = {by.sum() / was:+.1%} (95% {boot[100]:+.0f} to {boot[-101]:+.0f})")


if __name__ == "__main__":
    sets = pools(sys.argv[1]); big = {n: v for n, v in sets.items() if not n.startswith("small")}
    print("wide-gap-follows-best, no ceiling"); [compare(n, v, (3.5, .1, .5, 99.0, 0)) for n, v in big.items()]
    for title, rule in {"the same under the ceiling": (3.5, .1, .5), "gentler, under the ceiling": (4.25, .1, .75), "place 5 within 2.5": (3, 3, 3, 2.5), "place 5 within 2.25": (3, 3, 3, 2.25), "place 5 within 2": (3, 3, 3, 2),
                        "4 within 2.75, 5 within 2.25": (3, 3, 2.75, 2.25), "4 within 2.5, 5 within 2": (3, 3, 2.5, 2),
                        "5 within 2 + .1 best": (2, .1), "5 within 1.75 + .15 best": (1.75, .15), "5 within 1.5 + .2 best": (1.5, .2), "5 within 1.75 + .1 best": (1.75, .1)}.items():
        print(title, rule); [compare(n, v, rule) for n, v in sets.items()]
    half = {n: np.isin(v[0], np.unique(v[0])[::2]) for n, v in big.items()}
    families = {"by place alone": [(3.0, a, b, c) for a in (3, 2.75, 2.5) for b in (3, 2.75, 2.5, 2.25, 2) for c in (3, 2.75, 2.5, 2.25, 2, 1.75, 1.5) if a >= b >= c],
                "by place and best": list(itertools.product((2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5), (0, .05, .1, .15, .2, .3, .4), (0, .25, .5, .75, 1.0)))}
    for title, rules in families.items():
        for first in (True, False):
            here, there = ({n: part(v, half[n] == side) for n, v in big.items()} for side in (first, not first)); base = {n: [c.sum() for c in count(a, NOW)] for n, a in here.items()}
            for lost in ((0, 1), (1, 3)):
                tried = []
                for rule in rules:
                    x = {n: [c.sum() for c in count(a, rule)] for n, a in here.items()}
                    if all(x[n][0] >= base[n][0] - lost[0] and x[n][1] >= base[n][1] - lost[1] for n in x): tried.append((sum(x[n][2] / base[n][2] for n in x) / len(x), rule))
                noise, rule = min(tried); print(f"{title}, picked on half {int(first)} losing at most {lost} hits and whole answers a set: {rule}, other facts x{noise:.3f} there; on the other half")
                for n, a in there.items(): compare(f"  {n}", a, rule)
