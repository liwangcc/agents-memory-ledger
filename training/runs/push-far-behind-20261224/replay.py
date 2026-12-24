"""The rule over readings recorded before it existed: which facts it leaves out, and what a refit of the combined probability would do instead. Counts only.
    python replay.py <main checkout> <push-dev.jsonl> <push-locomo.jsonl>        the recordings are speed-20261223/record.py's
Right and wrong are facts summed over messages, as in push-rule-20261223/rules.py, whose rows and decisions these are."""
import json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "push-rule-20261223")); import rules


def recorded(main, dev, locomo):
    read = lambda p: [r for r in map(json.loads, Path(p).read_text(encoding="utf-8").splitlines()) if not r["degraded"]]
    gpt, out = read(dev), {}; out["GPT alone"], out["GPT long"], out["LoCoMo"] = [r for r in gpt if r["kind"] == "clean"], [r for r in gpt if r["kind"] != "clean"], read(locomo)
    main = Path(main); sys.path.insert(0, str(main / "training/runs/push-20261222")); import pick
    s = pick.Suite("old"); s.load("shipped"); sc, rows = s.scores["shipped"], []
    for r in s.rows:
        text = lambda f: s.facts[f"{r['store']}|{f}"]; w = r.get("whole"); x = dict(id=r["id"], kind=r["kind"], yes=r["yes"], unsure=r["unsure"], pieces=[dict(f, s=sc[f["q"], text(f["f"])]) for f in r.get("pieces", ())])
        if w: x["whole"] = dict(w, facts=[dict(f, s=sc[r["q"], text(f["f"])], words=f["f"] in w["words"]) for f in w["facts"]])
        rows.append(x)
    out["used R-A1, R-A2 alone"], out["the same, long"] = [r for r in rows if r["kind"] == "clean"], [r for r in rows if r["kind"] != "clean"]
    jd = json.loads((main / "benchmarks/results/scenario-v1/b1/jdev.json").read_text(encoding="utf-8")); pairs = list(dict.fromkeys((r["q"], d["doc"]) for r in jd for d in r["docs"]))
    sc = dict(zip(pairs, json.loads((main / "training/runs/push-20261222/work/scores-jdev-shipped.json").read_text()), strict=True)); russian = lambda t: any("\u0400" <= c <= "\u04ff" for c in t)
    out["J-dev"] = [dict(id=r["key"], yes=r["targets"], whole=dict(ask=r["ask"], cap=7, base=r["base"], facts=[dict(f=d["key"], s=sc[r["q"], d["doc"]], rank=0 if d["rank"] == 0 else 1, words=d["words"], ok=d["addable"]) for d in r["docs"]])) for r in jd if not russian(r["q"])]
    return out


def candidates(r):  # what judged_recall.decide may give of a whole message
    w = r.get("whole"); return [f for f in w["facts"] if f["f"] in w["base"] or f["rank"] is not None and f["rank"] < 5 and w["ask"] and (f["ok"] or f["s"] >= 3.0)] if w else []


chance = lambda f: rules.chance(f["s"], f["words"], f["rank"] == 0)


def given(r, own, near, far):
    got = [f for f in sorted(candidates(r), key=lambda f: -chance(f)) if chance(f) >= .10]; best = max((f["s"] for f in got), default=0); more = {}
    got = [f["f"] for f in got if f["s"] >= own or best - f["s"] <= (near if f["rank"] == 0 else far)][:(r.get("whole") or {}).get("cap", 0)]
    for f in (r.get("pieces") or ())[:5]:
        if chance(f) >= .40 and f["f"] not in got and (f["ok"] or f["s"] >= 3.0): more[f["f"]] = max(more.get(f["f"], 0), chance(f))
    return got + sorted(more, key=lambda f: -more[f])[:max(0, 5 - len(got))]


def tally(rows, *rule): return [(len((g := set(given(r, *rule))) & (y := set(r["yes"]))), len(g - y - set(r.get("unsure", ()))), bool(g & y)) for r in rows]


def interval(d): rng = random.Random(0); s = sorted(sum(rng.choices(d, k=len(d))) for _ in range(1000)); return f"({s[25]:+d} to {s[-26]:+d})"


def where(sets):
    """The facts given on the whole message's reading, by whether another one reads better: [right, wrong]."""
    n = {"the best": [0, 0], "after it, from 0": [0, 0], "after it, below 0": [0, 0]}
    for r in (r for v in sets.values() for r in v):
        got = [f for f in sorted(candidates(r), key=lambda f: -chance(f)) if chance(f) >= .10][:(r.get("whole") or {}).get("cap", 0)]
        for f in got:
            if f["f"] not in r.get("unsure", ()): n["the best" if f["s"] == max(g["s"] for g in got) else "after it, from 0" if f["s"] >= 0 else "after it, below 0"][f["f"] not in r["yes"]] += 1
    print(n)


def table(sets):
    base = {k: tally(v, -99, 99, 99) for k, v in sets.items()}; print("right/wrong/messages with a right one"); print(f"{'main':18s}", *(f"{k}: {'/'.join(str(sum(x[i] for x in t)) for i in range(3))};" for k, t in base.items()))
    for own, near, far in [(0, x, x) for x in (3, 4, 5, 6, 8)] + [(0, 8, 5), (0, 8, 4), (0, 8, 3), (-1, 5, 5), (.5, 5, 5), (1, 5, 5)]:
        d = {k: [[int(x[i]) - int(y[i]) for x, y in zip(tally(v, own, near, far), base[k])] for i in range(3)] for k, v in sets.items()}; every = [[x for v in d.values() for x in v[i]] for i in range(3)]
        print(f"own < {own}, the closest {near} behind, others {far}:", *(f"{k} {'/'.join(f'{sum(x):+d}' for x in v)};" for k, v in d.items()), f"all: right {sum(every[0]):+d} {interval(every[0])}, wrong {sum(every[1]):+d} {interval(every[1])}, messages {sum(every[2]):+d}")


def refit(sets):
    """The three weights of judged_recall.probability fitted again, writer left out, with and without the best other reading: wrong facts at main's number of right ones."""
    writer = {k: k.split()[0] if k.startswith("GPT") else "old" if "same" in k or "used" in k else k for k in sets}; rows = []
    for k, v in sets.items():
        for r in v:
            c = candidates(r)
            for f in c:
                if f["f"] not in r.get("unsure", ()): rows.append((k, f["f"] in r["yes"], f["s"], f["rank"] == 0, bool(f["words"]), max([g["s"] for g in c if g is not f], default=-12.0), chance(f)))
    name, y, s, near, words, other, now = (np.array(c) for c in zip(*rows)); who = np.array([writer[k] for k in name]); y = y.astype(float)

    def fit(A, t, w):
        A = np.column_stack([A, np.ones(len(A))]); b = np.zeros(A.shape[1])
        for _ in range(60): p = 1 / (1 + np.exp(-A @ b)); b -= np.linalg.solve((A * (w * p * (1 - p))[:, None]).T @ A + 1e-3 * np.eye(len(b)), A.T @ (w * (p - t)) + 1e-3 * b)
        return b
    print("wrong facts at main's number of right ones; main:", {k: int((1 - y)[(name == k) & (now >= .10)].sum()) for k in sets})
    for n, cols in {"the same three": [s, near, words], "and the best other reading": [s, near, words, np.maximum(other, 0)], "and the distance to it": [s, near, words, np.maximum(other - s, 0)]}.items():
        A, line = np.column_stack([np.asarray(c, float) for c in cols]), {}
        for k in sets:
            train, test = who != writer[k], name == k; size = {u: (who[train] == u).sum() for u in set(who[train])}; b = fit(A[train], y[train], np.array([train.sum() / size[u] / len(size) for u in who[train]]))
            order = np.argsort(-(np.column_stack([A[test], np.ones(test.sum())]) @ b)); need = y[test & (now >= .10)].sum(); line[k] = int(np.searchsorted(np.cumsum(y[test][order]), need) + 1 - need)
        print(f"   {n}:", line)


if __name__ == "__main__": sets = recorded(*sys.argv[1:4]); print({k: len(v) for k, v in sets.items()}); where(sets); table(sets); refit(sets)
