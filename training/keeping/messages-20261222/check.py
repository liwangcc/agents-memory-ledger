"""Format and balance check of the writer's batches (WRITER.md). Prints ids and counts, never text.
    python check.py            out/; writes messages.jsonl once nothing is wrong
    python check.py selftest"""
import collections, json, random, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2] / "benchmarks"), str(HERE.parents[1] / "recall")]
import near_twins, shortcuts
KINDS = {"R": ("rule", 110), "D": ("decision", 50), "F": ("fact", 50), "L": ("later", 40), "X": ("fix", 25), "T": ("talk", 25)}; ZH, BATCHES = 225, 6
IDS = {f"{k}{n:03}": kind for k, (kind, many) in KINDS.items() for n in range(1, many + 1)}
CELLS = ("keep_short", "plain_short", "keep_long", "plain_long"); SIZE = {("zh", "short"): (8, 60), ("zh", "long"): (80, 400), ("en", "short"): (5, 30), ("en", "long"): (50, 220)}
MARKS = re.compile(r"以后|今后|一律|都|不要|别|必须|记得|每次|永远|先|\b(?:always|never|from now on|every|must|don't|remember|first)\b", re.I)
NOW = re.compile(r"这次|这回|这一|这版|这批|这个|今天|今晚|刚才|刚刚|现在|眼下|暂时|待会|等会|一会|这会|\b(?:this|today|tonight|right now|just now|for now|current|currently)\b", re.I)
LASTING = re.compile(r"以后|今后|往后|一律|一直|每次|都[要按用得是放走]|默认|规矩|习惯|沿用|长期|固定|按这个|用这个|后面|之后|定了|\b(?:always|never|from now on|future|going forward|every time|by default|our|keep that|keep this)\b", re.I)
size = lambda text, lang: len(text) if lang == "zh" else len(text.split())
def faults(rows):
    out, seen = [], collections.Counter(r.get("id") for r in rows)
    out += [f"{i}: written {n} times" for i, n in seen.items() if n > 1] + [f"missing {sorted(IDS.keys() - seen.keys())[:5]}, {len(IDS.keys() - seen.keys())} in all"] * bool(IDS.keys() - seen.keys())
    for r in rows:
        if set(r) != {"id", "kind", "lang", "what", *CELLS} or not all(isinstance(v, str) and v.strip() == v and v and "\n" not in v for v in r.values()): out.append(f"{r.get('id')}: fields"); continue
        if IDS.get(r["id"]) != r["kind"] or r["lang"] not in ("zh", "en"): out.append(f"{r['id']}: id, kind or lang"); continue
        for c in CELLS:
            low, high = SIZE[r["lang"], c.split("_")[1]]
            if not low <= size(r[c], r["lang"]) <= high: out.append(f"{r['id']}: {c} has {size(r[c], r['lang'])}, {low} to {high}")
            if re.search(r"请?记住|记到记忆|记下来|remember this|save (?:this|it) to memory", r[c], re.I): out.append(f"{r['id']}: {c} asks to be remembered")
    return out
def balance(rows):
    """What tells keep from plain without understanding: each share or AUC must be about the same on both sides."""
    out, told = [], {}
    for form in ("short", "long"):
        sides = [[r[f"{side}_{form}"] for r in rows] for side in ("keep", "plain")]
        told[f"{form}: with a marker word, keep and plain"] = a, b = [round(sum(bool(MARKS.search(t)) for t in s) / len(s), 3) for s in sides]
        if abs(a - b) > .10: out.append(f"{form}: marker words in {a:.0%} of keep, {b:.0%} of plain; at most 10 points apart")
        zh = [[r[f"{side}_{form}"] for r in rows if r["lang"] == "zh"] for side in ("keep", "plain")]
        told[f"{form}: Chinese with no full stop or question mark"] = a, b = [round(sum(not re.search(r"[。？！?!]", t) for t in s) / max(1, len(s)), 3) for s in zh]
        if abs(a - b) > .10: out.append(f"{form}: no full stop in {a:.0%} of keep, {b:.0%} of plain; at most 10 points apart")
        pairs = [dict(q=r[f"{side}_{form}"], y=int(side == "keep"), group=r["id"]) for r in rows for side in ("keep", "plain")]; y = [p["y"] for p in pairs]
        told[f"{form}: length AUC"] = v = round(shortcuts.auc([len(p["q"]) for p in pairs], y), 3)
        if not .42 <= v <= .58: out.append(f"{form}: length tells the sides apart (AUC {v}; .42 to .58)")
        for name, words in (("for this time", NOW), ("for good", LASTING)):  # the first batch: 62% of plain said "this time", 10% of keep
            told[f"{form}: with a word {name}, keep and plain"] = a, b = [round(sum(bool(words.search(t)) for t in s) / len(s), 3) for s in sides]
            if abs(a - b) > .15: out.append(f"{form}: a word {name} in {a:.0%} of keep, {b:.0%} of plain; at most 15 points apart")
        told[f"{form}: wording AUC"] = v = round(shortcuts.auc(shortcuts.wording(pairs, "q"), y), 3)
        if v > .82: out.append(f"{form}: the words alone tell the sides apart (AUC {v}, at most .82)")
        n = max(near_twins.twins(s) for s in sides); told[f"{form}: near twins"] = n
        if n > .03 * len(rows): out.append(f"{form}: {n} near twins, at most 3%")
    zh = sum(r["lang"] == "zh" for r in rows); told["Chinese groups"] = zh
    if abs(zh - ZH) > 5: out.append(f"{zh} Chinese groups, {ZH} wanted")
    return out, told
def main():
    problems, rows = [], []
    for n in range(1, BATCHES + 1):
        path = HERE / f"out/batch-{n:02}.jsonl"
        try: rows += [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        except FileNotFoundError: problems.append(f"batch {n:02}: not there")
        except ValueError: problems.append(f"batch {n:02}: a line is not JSON")
    problems += faults(rows); told = {}
    if not problems: more, told = balance(rows); problems += more
    if not problems: (HERE / "messages.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print(json.dumps(dict(groups=len(rows), **told, problems=problems), ensure_ascii=False, indent=1)); return bool(problems)
def selftest():
    text = lambda n, side: "".join(random.Random(f"{n}/{side}").choices([chr(c) for c in range(0x4e00, 0x7000)], k=100))
    rows = [dict(id=i, kind=k, lang="zh", what="w", keep_short=text(n, 0)[:20], plain_short=text(n, 1)[:20], keep_long=text(n, 0), plain_long=text(n, 1)) for n, (i, k) in enumerate(IDS.items())]
    assert not faults(rows) and [p for p in balance(rows)[0] if "Chinese groups" not in p] == [], balance(rows)
    assert faults(rows[1:]) and faults([dict(rows[0], keep_short="短"), *rows[1:]]) and faults([dict(rows[0], keep_short="请记住这个项目用英文写提交"), *rows[1:]])
    assert any("marker" in p for p in balance([dict(r, keep_short="以后" + r["keep_short"]) for r in rows])[0]) and any("length" in p for p in balance([dict(r, keep_long=r["keep_long"] * 2) for r in rows])[0]); assert any("for this time" in p for p in balance([dict(r, plain_short="这次" + r["plain_short"]) for r in rows])[0]); print("selftest ok")
if __name__ == "__main__": selftest() if sys.argv[1:] == ["selftest"] else sys.exit(main())
