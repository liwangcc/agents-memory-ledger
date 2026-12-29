"""Where what the chosen passage adds comes from, once it has been chosen (choose.py): nothing is picked here.
    python where.py <folder of pick_hard.py> <plan.json of pick_hard.py> <passages.jsonl> <text> <threshold> <least logit>"""
import collections, json, re, statistics as st, sys
from pathlib import Path

import choose as c

HAN = re.compile(r"[\u3400-\u9fff]")


def whole_keys(facts):
    """{fact: its titles and keywords that at most 3 facts carry whole}: what branch coarse-routes calls a rare keyword."""
    keys = {f: {k.casefold().strip() for k in (t, *kw) if k and len(k.strip()) > 1} for f, (t, _, kw) in facts.items()}; df = collections.Counter(k for v in keys.values() for k in v); return {f: {k for k in v if df[k] <= 3} for f, v in keys.items()}


def stands(k, low): return k in low if HAN.search(k) else re.search(rf"(?<![a-z0-9]){re.escape(k)}(?![a-z0-9])", low) is not None


def main(plan, readings, k, cut, least):
    plan = json.loads(Path(plan).read_text(encoding="utf-8")); found = {(r["set"], r["id"]): r for r in map(json.loads, Path(readings).read_text(encoding="utf-8").splitlines())}; cut, least = float(cut), float(least)
    rec = {(key, i): r for key, s in plan["sets"].items() for f in s["records"] for i, r in c.load(str(Path(plan["root"]) / "e0" / f"{f}.jsonl")).items()}; n, read, every = collections.Counter(), [], collections.Counter()
    rare = {(key, s["store"]): whole_keys(s["facts"]) for key, p in plan["sets"].items() for s in json.loads(Path(p["path"]).read_text(encoding="utf-8"))[p["name"]]}
    for r in c.rows(plan, found):
        if not r["long"]: continue
        reads = rec[r["set"], r["m"]["id"]]["reads"]; read.append(sum(x[0] in ("whole", "piece", "two", "after") for x in reads)); marks = c.p.tell.__globals__["marks"](r["m"]); other = None if "labels" in r["m"] else "no"; room = c.CAP - len(r["main"]); seen = {x[2]: max([-99, *(y[6] for y in reads if y[2] == x[2] and y[0] in ("whole", "piece", "two"))]) for x in reads}
        kind = lambda x: "word: a whole rare keyword stands there" if any(stands(w, r["m"]["text"].casefold()) for w in rare[r["set"], r["m"]["store"]][x["fact"]]) else "word: a pair of Chinese characters" if HAN.search(x["word"]) else "word: of a Latin script, or a number"
        for x in r["found"]: every[kind(x)] += 1
        for x in [x for x in r["found"] if c.adds(x, k, cut, least, r["best"])][:max(0, room)]:
            v = marks.get(x["fact"], other); y = "right" if v in ("yes", "ctx") else "wrong" if v in ("no", "trap") else "no label"; one, many = x["reads"]["sentence"], x["reads"][k]
            for name in ("all", kind(x), "main had read it" if x["fact"] in seen else "main had not read it", "message over 500 characters" if len(r["m"]["text"]) > 500 else "message to 500 characters", "text longer than its sentence" if many[0] > one[0] else "text is its sentence", "the sentence alone gives it too" if c.adds(x, "sentence", cut, least, r["best"]) else "the sentence alone does not", f"rare word in {x['df']} fact(s)", "in the first sentence" if x["at"] == 0 else "in a later one", "given nothing by main" if not r["main"] else "main gave something"): n[name, y] += 1
    print(f"{k}, from {cut}, logit {least}; pairs main reads for a message of three sentences and more: mean {st.mean(read):.1f}")
    print("   of all facts found,", dict(every))
    for name in sorted({a for a, _ in n}, key=lambda a: (a != "all", a)): print(f"   {name:34s} right {n[name, 'right']:3d}, wrong {n[name, 'wrong']:3d}, no label {n[name, 'no label']:3d}")


if __name__ == "__main__": main(*sys.argv[2:])
