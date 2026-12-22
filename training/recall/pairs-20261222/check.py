"""Format check of the writer's batches (WRITER.md). Prints ids and counts, never text.
    python check.py            in/ against out/; writes pairs.jsonl once nothing is wrong
    python check.py make       (Claude) writes in/ from gpt-3 and gpt-4"""
import json, random, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; NEW = HERE.parent / "new-20261218"; BATCHES = 9
read = lambda p: [json.loads(line) for line in p.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
def write(path, rows): path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
def grams(t): t = "".join(t.lower().split()); return {t[i:i + 3] for i in range(len(t) - 2)}
def alike(a, b): a, b = grams(a), grams(b); return len(a & b) / max(1, len(a | b))
def make():
    left = {x["ref"] for x in json.loads((NEW / "decisions-long.json").read_text(encoding="utf-8"))["left_out"]}
    rows = [dict(id=r["id"], kind=r["kind"], fact1=r["fact"], q1=r["yes"].strip(), q2=r["no"].strip()) for s in ("gpt-3", "gpt-4") for r in read(NEW / f"{s}.jsonl")
            if r.get("no") and not {f"{r['id']}/yes", f"{r['id']}/no", f"{r['id']}/fact"} & left]
    random.Random(20261222).shuffle(rows)
    for d in ("in", "out"): (HERE / d).mkdir(exist_ok=True)
    for n in range(BATCHES): write(HERE / f"in/batch-{n + 1:02}.jsonl", rows[n::BATCHES])
    print(len(rows), "groups in", BATCHES, "batches")
def faults(given, got):
    out = []; ids = [r["id"] for r in given]
    if [r.get("id") for r in got] != ids: return [f"ids differ from the input: missing {sorted(set(ids) - {r.get('id') for r in got})[:5]}, or another order"]
    for g, r in zip(given, got):
        if set(r) == {"id", "skip"}: continue
        if set(r) != {"id", "fact2", "ask1", "ask2"} or not all(isinstance(v, str) and v.strip() == v and "\n" not in v for v in r.values()): out.append(f"{r['id']}: fields"); continue
        if not 50 <= len(r["fact2"]) <= 450: out.append(f"{r['id']}: fact2 has {len(r['fact2'])} characters")
        if any(not 4 <= len(r[k]) <= 180 for k in ("ask1", "ask2")): out.append(f"{r['id']}: length of a question")
        if alike(g["fact1"], r["fact2"]) >= .5: out.append(f"{r['id']}: fact2 is fact1 again")
        if max(alike(r["ask1"], g["q1"]), alike(r["ask2"], g["q2"]), alike(r["ask1"], r["ask2"])) >= .6: out.append(f"{r['id']}: a question that is there already")
    return out
def main():
    problems, pairs, skipped = [], [], 0
    for n in range(1, BATCHES + 1):
        given, path = read(HERE / f"in/batch-{n:02}.jsonl"), HERE / f"out/batch-{n:02}.jsonl"
        if not path.exists(): problems.append(f"batch {n:02}: not there"); continue
        try: got = read(path)
        except ValueError: problems.append(f"batch {n:02}: a line is not JSON"); continue
        bad = faults(given, got); problems += [f"batch {n:02}: {b}" for b in bad]
        if not bad: pairs += [dict(g, **r) for g, r in zip(given, got) if "skip" not in r]; skipped += sum("skip" in r for r in got)
    if skipped > 40: problems.append(f"{skipped} skipped, at most 40")
    if pairs:
        for name, share in (("fact2 the longer of the two facts", sum(len(r["fact2"]) > len(r["fact1"]) for r in pairs) / len(pairs)), ("ask1 longer than ask2", sum(len(r["ask1"]) > len(r["ask2"]) for r in pairs) / len(pairs))):
            if not .35 <= share <= .65: problems.append(f"{name}: {share:.0%}, wanted 35% to 65%")
        seen = {}
        for r in pairs:
            for k in ("fact2", "ask1", "ask2"):
                if r[k] in seen: problems.append(f"{r['id']}/{k} is {seen[r[k]]}")
                seen[r[k]] = f"{r['id']}/{k}"
    if not problems: write(HERE / "pairs.jsonl", pairs)
    print(json.dumps(dict(groups=len(pairs), skipped=skipped, problems=problems[:40], more=max(0, len(problems) - 40)), ensure_ascii=False, indent=1))
if __name__ == "__main__": make() if sys.argv[1:] == ["make"] else main()
