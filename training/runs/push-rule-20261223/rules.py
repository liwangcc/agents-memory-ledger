"""What a rule of the push path would give, over candidates and readings recorded through the product (speed-20261223/record.py) or kept
from earlier runs. Counts only, no text.
    python rules.py recorded <push-*.jsonl> ...          main's rule, the new one, and how many of the closest facts are read
    python rules.py kept <main checkout>                 GPT's held-out messages, the used R-A1 and R-A2, and J-dev, as push-20261222 kept them
Right and wrong are facts summed over messages: a right one is needed for the message, a wrong one is any other given. The interval is
the 95% one over messages drawn again, those of one group or question together."""
import collections, json, math, random, sys
from pathlib import Path

STRICT, WORDS, CLOSEST, BIAS = 0.5502, 0.5578, 2.3547, -2.1772  # judged_recall.py
NOW = dict(whole=.10, piece=.40, over=99.0, nearest=5, pairs=5)
NEW = dict(NOW, over=3.0)


def chance(s, words, closest): return 1 / (1 + math.exp(-(STRICT * s + WORDS * words + CLOSEST * closest + BIAS)))


def given(r, whole, piece, over, nearest, pairs):
    """judged_recall.decide, then pieces.added."""
    w, out = r.get("whole"), []
    if w:
        for f in w["facts"]:
            block, p = f["f"] in w["base"], chance(f["s"], f["words"], f["rank"] == 0)
            if (block or (f["rank"] is not None and f["rank"] < nearest and w["ask"] and (f["ok"] or f["s"] >= over))) and p >= whole: out.append((p, f["f"]))
        out = [f for _, f in sorted(out, key=lambda x: -x[0])[:w["cap"]]]
    best = {}
    for f in (r.get("pieces") or ())[:pairs]:
        p = chance(f["s"], f["words"], f["rank"] == 0)
        if p >= piece and f["f"] not in out and (f["ok"] or f["s"] >= over): best[f["f"]] = max(best.get(f["f"], 0), p)
    return out + sorted(best, key=lambda f: -best[f])[:max(0, 5 - len(out))]


def tally(rows, rule):
    out = []
    for r in rows:
        got, yes = set(given(r, **rule)), set(r["yes"]); out.append((len(got & yes), len(got - yes - set(r.get("unsure", ()))), bool(got & yes)))
    return out


def interval(d, groups, n=2000):
    by = collections.defaultdict(int)
    for x, g in zip(d, groups): by[g] += x
    v = list(by.values()); rng = random.Random(0); s = sorted(sum(rng.choices(v, k=len(v))) for _ in range(n)); return f"({s[n // 40]:+d} to {s[-n // 40 - 1]:+d})"


def compare(name, rows, rules, group=lambda r: r["id"]):
    base = tally(rows, NOW); need = sum(len(r["yes"]) for r in rows); has = [bool(r["yes"]) for r in rows]; groups = [group(r) for r in rows]
    print(f"== {name}: {len(rows)} messages, {need} facts needed by {sum(has)} | main gives {sum(a for a, *_ in base)} right ({sum(h for *_, h in base)} messages with one), {sum(b for _, b, _ in base)} wrong, {sum(b for (_, b, _), h in zip(base, has) if not h)} of them where nothing is needed")
    for title, rule in rules.items():
        t = tally(rows, rule); r, w = ([a[i] - b[i] for a, b in zip(t, base)] for i in (0, 1)); h = [int(a[2]) - int(b[2]) for a, b in zip(t, base)]
        print(f"   {title:44s} right {sum(r):+4d} {interval(r, groups):16s} messages with one {sum(h):+4d} (+{sum(x > 0 for x in h)} -{sum(x < 0 for x in h)}) | wrong {sum(w):+4d} {interval(w, groups):16s} of them where nothing is needed {sum(x for x, y in zip(w, has) if not y):+d}")


RULES = {"judge over names": NEW, "and the message from .11": dict(NEW, whole=.11), "and sentences from .35": dict(NEW, piece=.35)}
if __name__ == "__main__":
    if sys.argv[1] == "recorded":
        for p in sys.argv[2:]:
            rows = [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines()]; late = sum(bool(r["degraded"]) for r in rows); rows = [r for r in rows if not r["degraded"]]
            print(Path(p).name, "left out for a judge that did not answer:", late); deep = {f"{t}, {n} closest read": dict(x, nearest=n) for t, x in (("main's", NOW), ("new", NEW)) for n in (10, 20, 40)}
            kinds = ({"alone": lambda r: r["kind"] == "clean", "long": lambda r: r["kind"] != "clean"} if any(r["kind"] == "clean" for r in rows) else {"all": lambda r: True})
            for k, keep in kinds.items(): compare(f"{Path(p).stem} {k}", [r for r in rows if keep(r)], RULES | deep, lambda r: r["id"].split("/")[0] if len(kinds) > 1 else r["id"])
    else:
        main = Path(sys.argv[2]); sys.path.insert(0, str(main / "training/runs/push-20261222")); import pick
        for which in ("dev", "old"):
            s = pick.Suite(which); s.load("shipped"); sc = s.scores["shipped"]; rows = []
            for r in s.rows:
                text = lambda f: s.facts[f"{r['store']}|{f}"]; w = r.get("whole"); x = dict(id=r["id"], kind=r["kind"], yes=r["yes"], unsure=r["unsure"])
                if w: x["whole"] = dict(w, facts=[dict(f, s=sc[r["q"], text(f["f"])], words=f["f"] in w["words"]) for f in w["facts"]])
                x["pieces"] = [dict(f, s=sc[f["q"], text(f["f"])]) for f in r.get("pieces", ())]; rows.append(x)
            for k, keep in (("alone", True), ("long", False)): compare(f"{which} {k}", [r for r in rows if (r["kind"] == "clean") == keep], RULES, lambda r: r["id"].rsplit("/", 1)[0] if which == "dev" else r["id"])
        jd = json.loads((main / "benchmarks/results/scenario-v1/b1/jdev.json").read_text(encoding="utf-8")); pairs = list(dict.fromkeys((r["q"], d["doc"]) for r in jd for d in r["docs"]))
        sc = dict(zip(pairs, json.loads((main / "training/runs/push-20261222/work/scores-jdev-shipped.json").read_text()), strict=True)); russian = lambda t: any("\u0400" <= c <= "\u04ff" for c in t)
        rows = [dict(id=r["key"], q=r["q"], yes=r["targets"], whole=dict(ask=r["ask"], cap=7, base=r["base"], facts=[dict(f=d["key"], s=sc[r["q"], d["doc"]], rank=0 if d["rank"] == 0 else 1, words=d["words"], ok=d["addable"]) for d in r["docs"]])) for r in jd]
        for r in rows: r["kind"] = "clean"
        compare("J-dev, Chinese and English", [r for r in rows if not russian(r["q"])], RULES)
