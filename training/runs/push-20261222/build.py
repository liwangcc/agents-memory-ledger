"""The training and development sets of T1 (PLAN.md, README.md). Windows .venv, no model.   build.py <keeper dir>
Each group is two facts and up to four questions; a question that DeepSeek (recall/pairs-20261222/blind.py) reads otherwise than
the writer on either fact is left out whole, so every question kept meets one fact it fits and one it does not. Every reading of
a question is paired with both facts: alone, in a long message read whole, and the piece the product cuts out of another. Two
pieces of chatter a group go with a fact, and one reading of each question with another group's: not to give. 75 groups and a
quarter of the shells are held out for development.
Writes work/train.jsonl and work/dev.jsonl; prints counts only."""
import collections, json, random, re, sys
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[2]; N = ROOT / "training/runs/prompt-noise-20261221"; P = ROOT / "training/recall/pairs-20261222"
sys.path[:0] = [str(ROOT / "src"), str(P), str(P.parent), str(N), str(N / "work/comma")]
import check, comma, run, shortcuts
from agents_memory_ledger import user_input
from agents_memory_ledger.engine.semantic import pieces
FITS = dict(q1=1, ask1=1, q2=2, ask2=2); KINDS = ("request", "long", "over500"); DEV = 75
def groups():
    said = {ref: v[0] for r in check.read(P / "blind.jsonl") for ref, v in r["got"].items()}; out, dropped = [], collections.Counter()
    for n in range(1, check.BATCHES + 1):
        given, got = check.read(P / f"in/batch-{n:02}.jsonl"), check.read(P / f"out/batch-{n:02}.jsonl"); assert not check.faults(given, got), n
        for r in (dict(g, **r) for g, r in zip(given, got) if "skip" not in r):
            keep = []
            for q, fits in FITS.items():
                wrong = [f for f in (1, 2) if not (f == 1 and q in ("q1", "q2")) and said[f"{r['id']}/{q}/fact{f}"] != ("YES" if f == fits else "NO")]  # those two were judged on 2026-12-21
                if wrong: dropped[f"{r['kind']} {q}"] += 1
                else: keep.append(q)
            if {FITS[q] for q in keep} == {1, 2}: out.append(dict(r, keep=keep))
            else: dropped["group"] += 1
    return out, dropped
def sealed(keeper):
    texts = []
    for n in (3, 4):
        for w in json.loads((Path(keeper) / f"recall-acceptance-{n}/R-A{n}.json").read_text(encoding="utf-8"))["workspaces"]: texts += [f["content"] for f in w["facts"]] + [q["text"] for q in w["queries"]]
    return texts
def lang(t): return "zh" if re.search("[\u4e00-\u9fff]", t) else "en"
def shells():
    frames = [json.loads((N / f"frames-{w}.json").read_text(encoding="utf-8")) for w in ("dev", "test")]; out = {"train": {}, "dev": {}}; rng = random.Random(20261222)
    for l in ("zh", "en"):
        for k in KINDS:
            every = sorted({f for w in frames for f in w[l][k]}); rng.shuffle(every); cut = len(every) // 4
            out["dev"].setdefault(l, []).extend((k, f) for f in every[:cut]); out["train"].setdefault(l, []).extend((k, f) for f in every[cut:])
    return out
def readings(r, mine, forms):
    """rows of one group: the four questions wear the same shells, so nothing around a question tells which fact it fits."""
    rng = random.Random(r["id"]); every = [(k, f, s) for k, f in mine[lang(r["q1"])] for s in ("as is", "commas")]; rng.shuffle(every); out, spare = [], []
    row = lambda q, form, text, f, y: dict(group=r["id"], kind=r["kind"], ask=q, form=form, q=text, doc=r[f"fact{f}"], y=y)
    def dress(shell, q):
        k, f, s = shell; style = comma.commas if s == "commas" else str; return style(run.fill(f, q)), style(q).rstrip("。.？?！!；;,， ")
    whole = every[0]; cutting = []
    for shell in every[1:]:  # shells out of which the product cuts every question of the group in one piece
        cuts = {q: [p for p in pieces.split(dress(shell, r[q])[0]) if dress(shell, r[q])[1] in p] for q in r["keep"]}
        if all(c and len(pieces.split(dress(shell, r[q])[0])) > 1 for q, c in cuts.items()): cutting.append((shell, {q: c[0] for q, c in cuts.items()}))
        if len(cutting) == forms: break
    for q in r["keep"]:
        texts = [("alone", r[q]), ("whole", user_input.ends(dress(whole, r[q])[0], 500))] + [("piece", c[q]) for _, c in cutting]
        out += [row(q, form, t, f, int(FITS[q] == f)) for form, t in texts for f in (1, 2)]
    for shell, _ in cutting:
        m, core = dress(shell, r["ask1"]); spare += [p for p in pieces.split(m) if core not in p and len(p) >= 8 and shortcuts.shared(core, p) == 0]
    rng.shuffle(spare); return out + [row("chatter", "chatter", t, f, 0) for f, t in zip((1, 2), spare)]
def main(keeper):
    rows, dropped = groups(); texts = [check.grams(t) for t in sealed(keeper)]; own = [(r["id"], check.grams(r[k])) for r in rows for k in ("fact1", "fact2", "q1", "q2", "ask1", "ask2")]; worst = collections.Counter()
    where = collections.defaultdict(list)
    for n, h in enumerate(texts):
        for x in h: where[x].append(n)
    for i, g in own:  # only the texts that share a piece of three characters
        both = collections.Counter(n for x in g for n in where.get(x, ())); worst[i] = max([worst[i], *(c / len(g | texts[n]) for n, c in both.most_common(40))])
    close = {i for i, v in worst.items() if v >= .5}; rows = [r for r in rows if r["id"] not in close]
    random.Random(20261222).shuffle(rows); held = {r["id"] for r in rows[:DEV]}; mine = shells(); sets = {"train": [], "dev": []}
    for r in rows: s = "dev" if r["id"] in held else "train"; sets[s] += readings(r, mine[s], 1)
    for s in sets:  # one reading of each question with another group's fact of the kind it fits: the way the two are written does not tell the label
        part = [r for r in rows if (r["id"] in held) == (s == "dev")]; rng = random.Random(s); asked = collections.defaultdict(list)
        for x in sets[s]:
            if x["y"]: asked[x["group"], x["ask"]].append(x)
        for (g, q), xs in asked.items():
            other = rng.choice([r for r in part if r["id"] != g and lang(r["fact1"]) == lang(xs[0]["doc"])]); sets[s].append(dict(rng.choice(xs), form="other", doc=other[f"fact{FITS[q]}"], y=0))
    print("groups", len(rows), "of them held out", len(held), "| left out: questions the two judges read apart", dict(dropped), "| near R-A3 or R-A4:", len(close), "highest", round(max(worst.values()), 3))
    for s, p in sets.items():
        (H / f"work/{s}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in p), encoding="utf-8", newline="\n")
        print(s, len(p), "pairs,", sum(r["y"] for r in p), "to give", dict(collections.Counter(r["form"] for r in p)), "longest question", max(len(r["q"]) for r in p))
        for form in ("alone", "whole", "piece", None):
            part = [r for r in p if form in (None, r["form"]) and (form or r["form"] not in ("chatter", "other"))]; g = shortcuts.gauge(part); print("  ", form or "the three", {k: (v["auc"], "ok" if v["ok"] else "OUT") for k, v in g.items()})
if __name__ == "__main__": main(sys.argv[1])
