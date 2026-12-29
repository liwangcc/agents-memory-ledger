"""The 52 facts of bare-one.json that nobody has judged, for two blind judges, with mlp-20261228's pool.py and check.py; its judge/<tag>.
python judge.py pool <tag> | check <tag> [a b c] | split <tag> | write <tag>       write: labels-deep.jsonl here, one {"set","id","fact","score"} a line; nothing of mlp-20261228's labels is changed"""
import json, os, runpy, sys
from pathlib import Path
here = Path(__file__).resolve().parent; what, tag, *rest = sys.argv[1:]; os.chdir(here / "../mlp-20261228"); sys.path.insert(0, "."); sys.stdout.reconfigure(encoding="utf-8"); sys.argv = sys.argv[:1]
import common as c
D5 = json.load(open("../hard-20261226/corpus-work/d5/sets-d5-pooled.json", encoding="utf-8")); c.l.SETS.update(D5)
c.M.update({(s, m["id"]): (m, st["facts"]) for s, stores in D5.items() for st in stores for m in st["messages"] if not m.get("skip")})
if what == "pool":
    some = {}; [some.setdefault(f"{s}|{i}", []).append(f) for s, i, f in json.loads((here / "bare-one.json").read_text())]; p = here / "bare-pool.json"; p.write_text(json.dumps(some)); c.l.NEW = {*c.l.NEW, *D5}
    sys.argv = ["pool.py", tag, str(p)]; runpy.run_path("pool.py", run_name="__main__")
elif what == "check": import check; check.report(tag, rest or ("a", "b"))
elif what == "split": import settle; settle.split(tag)
elif what == "write":
    import check; a, b = check.answers(tag, "a"), check.answers(tag, "b"); t = check.answers(tag, "c") if (c.N / "judge" / tag / "c").exists() else {}; assert set(t) == {n for n in a if a[n] != b[n]}, "c is not complete"
    rows = [dict(set=k["set"], id=k["id"], fact=k["fact"], score=a[n] if a[n] == b[n] else sorted((a[n], b[n], t[n]))[1], a=a[n], b=b[n], c=t.get(n)) for n, k in sorted(check.key(tag).items()) if k["kind"] == "open"]; out = here / "labels-deep.jsonl"
    have = {(r["set"], r["id"], r["fact"]) for r in c.jl(out)} if out.exists() else set(); assert not have & {(r["set"], r["id"], r["fact"]) for r in rows}, "written already"
    with open(out, "a", encoding="utf-8", newline="\n") as f: f.write("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "labels", c.collections.Counter(r["score"] for r in rows), "| a and b alike", sum(a[n] == b[n] for n in a), "of", len(a))
