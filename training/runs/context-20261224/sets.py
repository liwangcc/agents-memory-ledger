"""The sets ways.py reads, from the banks with context and the older sets without.
    python sets.py <push-sets.json> <out.json> <bank.jsonl> [bank.jsonl ...]
context: each bank a store of its own, each message with what the agent had said last. dev, locomo: messages that were written to stand alone,
now after a reply of an agent to someone else (from the banks, drawn with a fixed seed): what unrelated words before a message do."""
import json, random, sys
from pathlib import Path

zh = lambda t: any("\u4e00" <= c <= "\u9fff" for c in t)
old, out, *banks = sys.argv[1:]; made, said = {"context": []}, {True: [], False: []}
for p in banks:
    rows = [json.loads(l) for l in Path(p).read_text(encoding="utf-8-sig").splitlines() if l.strip()]; name = Path(p).stem; store = dict(store=name, facts={}, messages=[])
    for r in rows:
        for f in r["facts"]: store["facts"][f"{r['id']}/{f['id']}"] = [f["title"], f["text"], f["keywords"]]
        for m in r["messages"]:
            last = m["before"][-1]["text"] if m["before"] else ""; labels = {f"{r['id']}/{x['fact']}": x["give"] for x in m["labels"]}
            store["messages"].append(dict(id=f"{r['id']}/{m['id']}", kind=r["kind"], text=m["text"], before=last, labels=labels, needs=m["needs_before"], today=r["date"]))
            if last: said[zh(last)].append(last)
    made["context"].append(store)
rng = random.Random(20261224); sets = json.loads(Path(old).read_text(encoding="utf-8"))
def after(messages): return [dict(id=i, kind=k, text=t, before=rng.choice(said[zh(t)]), right=y) for i, k, t, y in messages]
dev = sets["dev"][0]; alone, long = ([m for m in dev["messages"] if (m[1] == "clean") == c] for c in (True, False))
made["dev"] = [dict(store="dev", facts=dev["facts"], messages=after(alone + long[::3]))]
made["locomo"] = [dict(store=s["store"], facts=s["facts"], messages=after(s["messages"][::4])) for s in sets["locomo"] if s["store"] in ("0", "1", "8")]
Path(out).write_text(json.dumps(made, ensure_ascii=False), encoding="utf-8")
print({n: (len(v), "stores", sum(len(s["facts"]) for s in v), "facts", sum(len(s["messages"]) for s in v), "messages") for n, v in made.items()}, "agents' words", {k: len(v) for k, v in said.items()}, "median length", sorted(len(t) for v in said.values() for t in v)[sum(map(len, said.values())) // 2])
