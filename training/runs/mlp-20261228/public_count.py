"""LoCoMo and LongMemEval-S as pushed, the two versions on the questions both answered; counted as results/holographic-20261223/tokens.py and README count them. python public.py <folder> <tokenizer.json>"""
import collections, json, random, sys
from pathlib import Path
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R / "benchmarks"), str(R / "src")]; sys.stdout.reconfigure(encoding="utf-8")
from tokenizers import Tokenizer
from locomo_local import prepare
folder, tok = Path(sys.argv[1]), Tokenizer.from_file(sys.argv[2]); size = lambda t: len(tok.encode(t, add_special_tokens=False).ids)
facts = [{f["id"]: size(f["content"]) for f in prepare(s)["facts"]} for s in json.loads((R / "training/runs/expand-20261223/work/locomo10.json").read_bytes())]
def load(v): return {(r["set"], r["i"], r["qid"]): r for p in folder.glob(f"{v}-?.jsonl") for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if not r["late"]}
runs = {"main": load("main"), "new": load("new")}; both = [k for k in runs["main"] if k in runs["new"]]
old = {("locomo", i, r["qid"]): r for i in range(10) for r in json.loads((R / f"results/holographic-20261223/locomo-dated-{i}-push-int8-now.json").read_bytes())["rows"]}
def span(d, g, n=2000):
    by = collections.defaultdict(float); [by.__setitem__(k, by[k] + x) for x, k in zip(d, g)]; v = list(by.values()); rng = random.Random(0); s = sorted(sum(rng.choices(v, k=len(v))) for _ in range(n)); return f"({s[n // 40]:+.0f} to {s[-n // 40 - 1]:+.0f})"
hit = lambda r: bool(set(r["shown"]) & set(r["gold"]))
ev = [k for k in both if k[0] == "locomo" and runs["main"][k]["category"] != 5 and runs["main"][k]["gold"]]; print("LoCoMo, questions both answered:", sum(k[0] == "locomo" for k in both), "of 1986, with evidence", len(ev))
for name, r in (("2026-12-23, as published", old), *runs.items()):
    body = sum(facts[k[1]][f] for k in ev for f in r[k]["shown"]); good = sum(facts[k[1]][f] for k in ev for f in r[k]["shown"] if f in r[k]["gold"]); print(f"   {name:26s} hits {sum(hit(r[k]) for k in ev)} ({100 * sum(hit(r[k]) for k in ev) / len(ev):.1f}%) | evidence {100 * good / body:.1f}% of the tokens | noise {(body - good) / len(ev):.1f} tokens a question | given {body / len(ev):.1f} | facts {sum(len(r[k]['shown']) for k in ev) / len(ev):.2f}")
d = [hit(runs["new"][k]) - hit(runs["main"][k]) for k in ev]; print(f"   new against main: hits +{d.count(1)} -{d.count(-1)} = {sum(d):+d} {span(d, [k[1] for k in ev])} (conversations drawn again)")
hard = [k for k in both if k[0] == "locomo" and runs["main"][k]["category"] == 5]; print("   adversarial", len(hard), {n: f"nothing given {sum(not r[k]['shown'] for k in hard)}" for n, r in runs.items()})
L = [k for k in both if k[0] == "lme"]; up = [k for k in L if runs["main"][k]["category"] == "update"]; no = [k for k in L if runs["main"][k]["category"] == "abstain"]; of = lambda r, k: {f.split("P")[0] for f in r[k]["shown"]}
print("LongMemEval-S:", len(up), "updates,", len(no), "to refuse")
for n, r in runs.items(): print(f"   {n:26s} updates with evidence {sum(bool(of(r, k) & set(r[k]['gold'])) for k in up)}, with all of it {sum(set(r[k]['gold']) <= of(r, k) for k in up)} | to refuse: nothing given {sum(not r[k]['shown'] for k in no)}, facts {sum(len(r[k]['shown']) for k in no)}")
