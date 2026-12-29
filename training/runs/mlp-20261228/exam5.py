"""The exam R-D5 as PICK.md says it: net = right gained + wrong gone - right lost - wrong added, against main of the same day; topics drawn again 2,000 times.
    python exam5.py <sets.json> <prefix: D5, or D4 for a dry run> <main's folder> <candidate's folder> ...      a folder holds <prefix>C.jsonl and <prefix>G.jsonl
Labels are the sealed ones, with the pool's when <sets.json> is the pooled one: yes and ctx are right, no and trap are wrong, unsure counts neither way. A fact that nobody labelled stops the count (BARE=1: counted as neither, and told).
Messages that are degraded or missing in any of the recordings are left out for all."""
import json, os, sys
from common import *; import count
sets, prefix, first, *others = sys.argv[1:]; every = json.load(open(sets, encoding="utf-8")); PARTS = [prefix + "C", prefix + "G"]
msgs = {(p, m["id"]): m for p in PARTS for st in every[p] for m in st["messages"]}
def recs(d): return {(p, i): r for p in PARTS for i, r in l.load(Path(d) / f"{p}.jsonl").items()}
all_ = {d: recs(d) for d in (first, *others)}; kept = [k for k in msgs if all(k in r and not r[k]["degraded"] for r in all_.values())]
print(f"{len(msgs)} messages, {len(kept)} counted; degraded or missing:", {Path(d).name: sum(k not in r or bool(r[k]["degraded"]) for k in msgs) for d, r in all_.items()})
a = {k: all_[first][k]["given"] for k in kept}; out = {}
for d in others:
    b = {k: all_[d][k]["given"] for k in kept}; rs = count.rows(msgs, a, b, os.environ.get("BARE") != "1"); print("==", Path(d).name); res = {}
    for title, some in ((PARTS[0], [r for r in rs if r[0] == PARTS[0]]), (PARTS[1], [r for r in rs if r[0] == PARTS[1]]), ("both", rs)):
        o = res[title] = count.line(some)
        print(f"   {title:5s} {o['messages']:4d} | right +{o['right_gained']} -{o['right_lost']} ({o['right_span']}) | wrong -{o['wrong_gone']} +{o['wrong_added']} ({o['wrong_span']}) | NET {o['net']:+d} ({o['span']}) | messages with a right fact +{o['msg_gained']} -{o['msg_lost']} ({o.get('msg_span')})")
    low = lambda s: int(str(s).split("..")[0] if ".." in str(s) else s[0]); high = lambda s: int(str(s).split("..")[1] if ".." in str(s) else s[1])
    B = res["both"]; tests = {"net's interval wholly above 0": low(B["span"]) > 0, "net above 0 on each part": all(res[p]["net"] > 0 for p in PARTS), "right facts not surely fewer": high(B["right_span"]) >= 0, "messages with a right fact not surely fewer": high(B["msg_span"]) >= 0}
    print("   ->", tests, "=> BY NET (latency apart):", "PASSES" if all(tests.values()) else "does not pass"); out[Path(d).name] = dict(res, tests=tests)
    kinds = collections.defaultdict(list); [kinds[msgs[r[0], r[7]].get("cat")].append(r) for r in rs] if len(rs[0]) > 7 else None
    for c, some in kinds.items(): o = count.line(some); print(f"      {c:6s} {o['messages']:4d} | right +{o['right_gained']} -{o['right_lost']} | wrong -{o['wrong_gone']} +{o['wrong_added']} | net {o['net']:+d} | messages +{o['msg_gained']} -{o['msg_lost']}")
if os.environ.get("SAVE"): Path(os.environ["SAVE"]).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
