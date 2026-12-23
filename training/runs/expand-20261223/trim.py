"""How few facts the second round can read: the product's widen.py on LoCoMo with each word search cut at n, on readings already made (noise.py product, score). Nothing new is read.
    python trim.py <work> [what to take off an added pair's reading]"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(HERE), str(ROOT / "benchmarks"), str(ROOT / "src")]
import locomo_local
from noise import rule
from agents_memory_ledger import host  # noqa: F401 - sets the engine up
from agents_memory_ledger.engine.semantic import widen
work, off = Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 0.14; load = lambda n: json.loads((work / n).read_text(encoding="utf-8"))
saved = np.load(ROOT / "training/runs/pipeline-20261219/work/vectors-words.npz"); table = dict(zip(saved["words"].tolist(), saved["vectors"])); zero = np.zeros(1024, np.float32)
meta, got = load("meta.json"), load("scores.json") | load("scores-product.json"); lists, search = {}, widen._search; found = []
widen._search = lambda *a: (found.append(search(*a)), found[-1])[1]
for i, sample in enumerate(json.loads((work / "locomo10.json").read_bytes())):
    f = locomo_local.prepare(sample); facts = {x["id"]: x["content"] for x in f["facts"]}; give = lambda ws: {t: table.get(t, zero) for t in ws}; w = widen.Widener(give); w._vectors = {t: table.get(t, zero) for v in facts.values() for t in widen.tokens(v) if widen.telling(t)}
    for q in f["queries"]: found.clear(); w.more(q["text"], facts, meta[f"{i}/{q['id']}"]["read"], give); lists[f"{i}/{q['id']}"] = (found[0], found[1] if len(found) > 1 else [])


def tally(name, pick, half=None):
    ks = [k for k in meta if half is None or (int(k.split("/")[0]) < 5) == half]; s = {k: rule(meta[k]["read"] | {x: got[f"{k}|{x}"] - off for x in pick(k)}) for k in ks}; a = [k for k in ks if meta[k]["gold"]]
    return dict(name=name, read=sum(len(set(pick(k))) for k in ks) / len(ks), hit=sum(bool(set(meta[k]["gold"]) & set(s[k])) for k in a), full=sum(set(meta[k]["gold"]) <= set(s[k]) for k in a), extra=sum(len(set(s[k]) - set(meta[k]["gold"])) for k in a), none=sum(len(s[k]) for k in ks if meta[k]["category"] == 5))


both = lambda n, m: lambda k: list(dict.fromkeys(lists[k][0][:n] + lists[k][1][:m]))
def agreed(n):  # the ones both searches found first, then turn by turn
    def pick(k):
        a, b = lists[k]; order = [x for x in a if x in b] + [x for p in zip(a + [None] * 10, b + [None] * 10) for x in p if x]; return list(dict.fromkeys(order))[:n]
    return pick


print("cut | read more | hit /1527 | all of it | extra | shown on the 446 without an answer | hit on conversations 0-4, 5-9")
for name, pick in [("none", lambda k: [])] + [(f"{n}+{m}", both(n, m)) for n, m in ((10, 10), (8, 8), (6, 6), (5, 5), (4, 4), (3, 3), (2, 2), (0, 10), (0, 5), (10, 0), (5, 0))] + [(f"best {n}", agreed(n)) for n in (12, 10, 8, 6, 4)]:
    r = tally(name, pick); print(f"{r['name']:>8} | {r['read']:4.1f} | {r['hit']} | {r['full']} | {r['extra']} | {r['none']} | {tally(name, pick, True)['hit']}, {tally(name, pick, False)['hit']}")
