"""The question sets the readings are compared on, small enough to send: every fact once, every question with the ids it was read against.
    python sets.py <main checkout> <out.json>
locomo: what the INT8 wide pool read on 2026-12-20, all 1,986 questions. long: 24 stores by GPT (half Chinese), 1,200 questions, their
pools of 2026-12-21. lme: the 102 LongMemEval questions, one store each, in the same wide pool."""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks"))
import locomo_local

main, out = Path(sys.argv[1]), Path(sys.argv[2])
runs, sets = main / "training/runs", {"locomo": [], "long": [], "lme": []}
for i, sample in enumerate(json.loads((runs / "expand-20261223/work/locomo10.json").read_bytes())):
    fixture = locomo_local.prepare(sample)
    read = json.loads((runs / f"sidecar-20261220/work/int8/locomo-{i}.json").read_text(encoding="utf-8"))
    sets["locomo"].append(dict(store=str(i), facts={f["id"]: f["content"] for f in fixture["facts"]}, questions=[
        dict(key=f"{i}/{q['id']}", q=q["text"], gold=q["gold"], kind=q["category"], ids=[k.split("|", 1)[1] for k, _ in read[f"{i}/{q['id']}"]["read"]],
             was=[v for _, v in read[f"{i}/{q['id']}"]["read"]]) for q in fixture["queries"]]))
work = runs / "long-20261221/work"
raw, pools, base = (json.loads((work / n).read_bytes()) for n in ("raw_stores.json", "pools.json", "scores_base.json"))
for s in raw["stores"]:
    sets["long"].append(dict(store=s["store_id"], facts=dict(zip(s["turn_ids"], s["docs"])), questions=[
        dict(key=q["key"], q=q["q"], gold=q["evidence"], kind=q["type"], ids=pools[q["key"]], was=base[q["key"]]) for q in s["questions"]]))
corpus = json.loads((runs / "rerank-cross-20261219/work/corpus.json").read_bytes())["lme"]
for i, lib in enumerate(corpus):
    read = json.loads((runs / f"sidecar-20261220/work/int8/lme-{i}.json").read_text(encoding="utf-8"))
    sets["lme"].append(dict(store=str(i), facts={k: lib["facts"][k] for q in lib["queries"] for k, _ in read[q["key"]]["read"]}, questions=[
        dict(key=q["key"], q=q["q"], gold=None, kind=None, ids=[k for k, _ in read[q["key"]]["read"]], was=[v for _, v in read[q["key"]]["read"]]) for q in lib["queries"]]))
out.write_text(json.dumps(sets, ensure_ascii=False), encoding="utf-8")
for name, stores in sets.items():
    print(name, len(stores), "stores", sum(len(s["questions"]) for s in stores), "questions", sum(len(q["ids"]) for s in stores for q in s["questions"]), "pairs")
