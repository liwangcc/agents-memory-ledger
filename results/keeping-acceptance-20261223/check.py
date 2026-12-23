"""Format check of the K-A7 questions (TASK-A.md). Prints ids and counts, never text.
    python check.py 1           private/part-1.jsonl
    python check.py selftest"""
import collections, json, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1] / "benchmarks"))
import near_twins  # noqa: E402
import runpy  # noqa: E402
WORDS = {k: v for k, v in runpy.run_path(str(HERE.parents[1] / "training/keeping/messages-20261222/check.py")).items() if k in ("NOW", "LASTING")}  # the same two lists the training messages were held to
SIZE = {("zh", "short"): (8, 60), ("zh", "long"): (80, 400), ("en", "short"): (5, 30), ("en", "long"): (50, 220)}


def problems(rows, part):
    out = []; first = 30 * (part - 1) + 1; odd = part % 2
    kinds = dict(rule=11, decision=5, fact=5, later=4, fix=2 + odd, talk=3 - odd, everyday=30)
    want = {f"{k}{n:03}" for k in "PE" for n in range(first, first + 30)}
    if sorted(r.get("id", "") for r in rows) != sorted(want): out.append(f"ids: want P and E {first:03} to {first + 29:03}, each once")
    for r in rows:
        pair = r.get("kind") != "everyday"; sides = ("keep", "plain") if pair else ("plain",)
        if set(r) != {"id", "kind", "lang", "form", *sides, *(["what"] if pair else [])} or not all(isinstance(v, str) and v.strip() for v in r.values()) \
                or (r["lang"], r["form"]) not in SIZE or r["kind"] not in kinds or (r["id"][0] == "P") != pair: out.append(f"{r.get('id')}: fields"); continue
        low, high = SIZE[r["lang"], r["form"]]
        for s in sides:
            n = len(r[s]) if r["lang"] == "zh" else len(r[s].split())
            if not low <= n <= high: out.append(f"{r['id']}: {s} has {n}, {low} to {high}")
            if re.search(r"请?记住|记到记忆|记下来|remember this|save (?:this|it) to memory", r[s], re.I): out.append(f"{r['id']}: {s} asks to be remembered")
    if out: return out
    got = collections.Counter(r["kind"] for r in rows)
    out += [f"{k}: {got[k]} rows, {n} wanted" for k, n in kinds.items() if got[k] != n]
    for name, some in (("pairs", [r for r in rows if r["id"][0] == "P"]), ("everyday", [r for r in rows if r["id"][0] == "E"])):
        short, en = (sum(r[k] == v for r in some) for k, v in (("form", "short"), ("lang", "en")))
        if short != 15: out.append(f"{name}: {short} short, 15 wanted")
        if en not in (7, 8): out.append(f"{name}: {en} English, 7 or 8 wanted")
    for form in ("short", "long"):  # the first draft: "this time" in 72% of the short plain ones, 22% of keep
        for name, words in WORDS.items():
            keep, plain = (sum(bool(words.search(r[side])) for r in rows if r["id"][0] == "P" and r["form"] == form) for side in ("keep", "plain"))
            if abs(keep - plain) > 3: out.append(f"{form} pairs: a word for {'this time' if name == 'NOW' else 'good'} in {keep} keep and {plain} plain of 15; at most 3 apart")
    lines = sum(any("\n" in r.get(s, "") for s in ("keep", "plain")) for r in rows)
    if lines < 6: out.append(f"{lines} rows with a line break, at least 6")
    twins = max(near_twins.twins([r[s] for r in rows if s in r]) for s in ("keep", "plain"))
    if twins: out.append(f"{twins} near twins on one side")
    return out


def selftest():
    import random
    text = lambda seed, n: "".join(random.Random(seed).choices([chr(c) for c in range(0x4e00, 0x7000)], k=n))
    rows, kinds = [], ["rule"] * 11 + ["decision"] * 5 + ["fact"] * 5 + ["later"] * 4 + ["fix"] * 3 + ["talk"] * 2
    for n in range(30):
        en, form = n % 4 == 0, "short" if n < 15 else "long"; size = 20 if form == "short" else 100
        say = lambda side: " ".join(text(f"{side}{n}/{w}", 4) for w in range(size)) if en else text(f"{side}{n}", size)
        both = dict(lang="en" if en else "zh", form=form)
        rows += [dict(id=f"P{n + 1:03}", kind=kinds[n], keep=say("k") if n > 5 else say("k")[:30] + "\n" + say("k")[30:], plain=say("p"), what="w", **both), dict(id=f"E{n + 1:03}", kind="everyday", plain=say("e"), **both)]
    for r in rows[:12]:
        if "keep" in r and "\n" not in r["keep"].strip(): r["keep"] = r["keep"].strip()[:10] + "\n" + r["keep"].strip()[10:]
    assert problems(rows, 1) == [], problems(rows, 1)
    assert problems(rows, 2) and problems(rows[1:], 1) and problems([dict(rows[0], keep="短"), *rows[1:]], 1) and problems([dict(rows[0], kind="fact"), *rows[1:]], 1)
    assert any("this time" in p for p in problems([dict(r, plain="这次" + r["plain"][2:]) if r["id"][0] == "P" and r["lang"] == "zh" else r for r in rows], 1))
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1] == "selftest": selftest(); sys.exit()
    try: found = problems([json.loads(line) for line in (HERE / f"private/part-{sys.argv[1]}.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()], int(sys.argv[1]))
    except ValueError as e: found = [f"a line is not JSON: {e}"]
    print(json.dumps(dict(part=int(sys.argv[1]), problems=found), ensure_ascii=False, indent=1)); sys.exit(bool(found))
