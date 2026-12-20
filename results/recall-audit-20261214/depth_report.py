"""Analyze the fixed-score, first-hop LoCoMo replay and the original publication as separate baselines."""
import csv
import gzip
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from depth_score import candidates, decide, DEPTHS
from agents_memory_ledger.engine.semantic import judged_recall as rule
from shared_reader import source
from locomo_local import prepare

def rule_prob(d, row):
    return rule.probability(row["scores"][d[0]], d[3], d[1] == 0)


root = Path(__file__).parent
work = Path(sys.argv[2])
data = source(sys.argv[1])
with Path("results/full-local/queries.csv").open(encoding="utf-8-sig", newline="") as stream:
    original = {(int(r["index"]),r["qid"],r["mode"]):r for r in csv.DictReader(stream)
                if r["task"] == "locomo" and r["mode"] in ("ledger","hindsight-local","bge")}
assert len(original) == 1986*3
aggregates = defaultdict(Counter)
stages = defaultdict(Counter)
temporal = []
all_rows = []
for i, sample in enumerate(data):
    fx = prepare(sample)
    scores = json.loads((work / f"scores-{i}.json").read_bytes())
    dates = json.loads((work / f"dates-{i}.json").read_bytes())
    for q,row in zip(fx["queries"], scores, strict=True):
        j = q["id"]
        assert j == row["qid"]
        l,h,b = (original[i,j,k] for k in ("ledger","hindsight-local","bge"))
        gold = set(l["gold"].split())
        assert set(q["gold"]) == gold
        adv = l["cat"] == "5"
        valid = bool(gold) and not adv
        base = set(row["base"])
        published = l["shown"].split()
        modes = {str(k): decide(row,row["scores"],k) for k in DEPTHS}
        changed = {**row, "docs":[[*d[:4],int(d[4] or d[0] in dates.get(j,[]))] for d in row["docs"]]}
        modes["date5"] = decide(changed,row["scores"],5)
        modes["date10"] = decide(changed,row["scores"],10)
        hit5 = bool(gold.intersection(modes["5"][0][:5]))
        comp5 = gold <= set(modes["5"][0][:5])
        for mode,(seq,ptr) in modes.items():
            top = seq[:5]
            assert not set(seq).intersection(ptr)
            if valid:
                for label in [mode, mode+"/segment"+str(i), mode+"/cat"+l["cat"]]:
                    c = aggregates[label]
                    got = gold.intersection(top)
                    c.update(n=1, hits=int(bool(got)), complete=int(gold<=set(top)), items=len(top),
                             matched=len(got), added=int(not hit5 and bool(got)), lost=int(hit5 and not got),
                             gained_complete=int(not comp5 and gold<=set(top)), lost_complete=int(comp5 and not gold<=set(top)),
                             empty=int(not seq), read=len(candidates(row, int(mode.removeprefix("date")))))
            if adv:
                aggregates[mode].update(adv=1, adv_any=int(bool(seq)), adv_items=len(top))
            aggregates[mode].update(identical_published=int(top==published), all_questions=1)
        stage = ""
        new = {"i":i, "qid":j,"cat":l["cat"], "published":published,"arms":modes, "inputs":row,
               "changed_names":dates.get(j,[])}
        if valid and l["hit"]=="0":
            if gold.intersection(l["pointers"].split()):
                stage = "pointer"
            elif gold.intersection(l["extra"].split()):
                stage = "tail"
            elif gold.intersection(b["shown"].split()):
                stage = "BGE5"
            elif h["hit"] == "1":
                stage = "H_only"
            else:
                stage = "none"
            loc = "outside"
            for k in DEPTHS:
                if any(d[0] in gold for d in candidates(row,k)):
                    loc = str(k)
                    break
            new.update(stage=stage, depth=loc, hindsight=h["hit"])
            for grp in ["all",stage]+(["H_hit/"+stage] if h["hit"]=="1" else [])+(
                    ["time", "time/"+stage] if l["cat"]=="2" else []):
                c = stages[grp]
                c.update(n=1)
                c[loc]+=1
                for k in DEPTHS:
                    docs = [d for d in candidates(row,k) if d[0] in gold]
                    ok = [d for d in docs if d[0] in base or d[4]]
                    passed = [d for d in docs if rule_prob(d,row) >= .2]
                    c["eligible"+str(k)] += bool(ok)
                    c["high"+str(k)] += bool(passed)
                    c["high_but_blocked"+str(k)] += bool(passed) and not any(d in ok for d in passed)
                for mode,(seq,_) in modes.items():
                    hit = bool(gold.intersection(seq[:5]))
                    c["hit"+mode] += hit
                    c["gain"+mode] += hit and not hit5
            if l["cat"]=="2":
                def adjacent(ref):
                    day, turn = ref.split(":")
                    return {f"{day}:{int(turn)+offset}" for offset in (-1,1)}
                nearby = set().union(*(adjacent(fid) for fid in gold))-gold
                neighbors = [d[1]+1 for d in row["docs"] if d[0] in nearby and d[1] < 20]
                temporal.append(dict(index=i,qid=j,stage=stage,depth=loc,
                                     min_neighbor_rank20=min(neighbors,default=""),
                                     published_neighbor=int(bool(nearby.intersection(published))),
                                     answer_f1=round(float(l["f1"]),4),
                                     date=int(j in dates),gold=" ".join(sorted(gold)),
                                     hit5=int(hit5),hit10=int(bool(gold.intersection(modes["10"][0][:5]))),
                                     hit20=int(bool(gold.intersection(modes["20"][0][:5]))),
                                     hitdate5=int(bool(gold.intersection(modes["date5"][0][:5])))))
        all_rows.append(new)
for mode in ("5","10","20","date5","date10"):
    c = aggregates[mode]
    assert (c["all_questions"],c["n"],c["adv"]) == (1986,1527,446)
    c["precision"] = 100*c["matched"]/c["items"]
    print(mode,dict(c))
print("H_only",dict(stages["H_only"]))
assert [stages["H_hit/"+k]["n"] for k in ("pointer","tail","BGE5","H_only")] == [46,8,31,77]
assert len(temporal) == 84
with (root/"time-misses.csv").open("w",newline="",encoding="utf8") as f:
    writer=csv.DictWriter(f,fieldnames=list(temporal[0]))
    writer.writeheader()
    writer.writerows(temporal)
latency = {}
timings = json.loads((root/"latency.json").read_bytes())
for k in DEPTHS:
    rows = [r for r in timings if r["k"]==k]
    assert len(rows) == 60
    ms = [r["ms"] for r in rows]
    latency[str(k)] = dict(n=len(rows), mean_pairs=statistics.mean(r["n"] for r in rows),
                           p50=np.percentile(ms,50), p95=np.percentile(ms,95))
print(latency)
(root/"depth.json").write_text(json.dumps(dict(aggregates=aggregates, stages=stages, latency=latency),indent=1)+"\n")
with (root/"depth-rows.jsonl.gz").open("wb") as stream:
    stream.write(gzip.compress("".join(json.dumps(r)+"\n" for r in all_rows).encode(),mtime=0))
