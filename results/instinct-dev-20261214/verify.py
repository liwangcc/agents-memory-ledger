"""Independently verify archived scores, token pooling and both fixed-policy replays."""
import json
import math
import numpy as np
import inputs as x
from v4_data import file_sha
from scenario_select import j_metrics
from scenario_b2 import s_metrics

report=x.load(x.out/"report.json")
assert set(report["receipts"])=={f"wsl-{k}.json" for k in ("live","base","instinct")}|{"win-live.json","win-instinct.json"}
assert report["input_sha256"]==x.text_sha
assert report["arms"]["live"]==report["arms"]["archived"]
assert all(r["maximum"]==0 for r in report["live_diff"].values())
assert sum(r["n"] for r in report["live_diff"].values())==5739
assert all(x.load(x.out/p,h)["meta"]["gpu"]==x.lock["scorer"]["device"] for p,h in report["receipts"].items())
for arm in ("live","base","instinct","merged"):
    model="instinct" if arm=="merged" else arm
    raw=x.load(x.out/f"wsl-{model}.json")
    assert not raw["meta"]["quick"] and raw["meta"]["n"]==5739
    assert raw["meta"]["max_tokens"]<=512
    assert raw["meta"]["versions"]==x.lock["scorer"]["versions"]
    def score(v):
        n=len(v)//2
        if arm=="merged":
            assert n==4
            values=np.exp(np.array(v)-max(v))
            return math.log(float(values[n:].sum()/values[:n].sum()))
        return v[n]-v[0]
    a=report["arms"][arm]
    old=[math.log1p(math.exp((1-2*y)*score(raw["logits"]["internal"][key])))
         for key,y,_,_ in x.rows if key.startswith("lib_")]
    assert len(old)==2592 and abs(sum(old)/len(old)-a["old_loss"])<1e-12
    for split,table,check in (("jdev",x.j,j_metrics),("sdev",x.s,s_metrics)):
        scores={k:{d:score(vals) for d,vals in docs.items()} for k,docs in raw["logits"][split].items()}
        actual,receipts=check(table,scores)
        assert all(a[split]["default"][k]==v for k,v in actual.items())
        assert len(raw["ms"][split])==sum(bool(r["docs"]) for r in table)
        assert all(ms>0 and math.isfinite(ms) for ms in raw["ms"][split].values())
    assert a["jdev"]["same_query_pairs"]["n"]==1443
    assert a["sdev"]["same_doc_pairs"]["n"]==274
    assert a["sdev"]["same_query_pairs"]["n"]==162
    assert a["same_query"]["n"]==68 and a["same_document"]["n"]==170
    assert a["upper"]["W25_Z10"]["Z"]<=10 and a["upper"]["W25_Z10"]["W"]<=25
for split in ("jdev","sdev"):
    keys=[x.load(x.out/f"win-{k}.json")["ms"][split].keys() for k in ("live","instinct")]
    assert keys[0]==keys[1]
assert report["arms"]["archived"]["upper"]["W25_Z10"]["H"]==119
assert report["arms"]["B2-2"]["upper"]["W25_Z10"]["H"]==117
print("Verified 5 GPU receipts, 5,739 exact LIVE scores, 4 independent replays, paired Windows sample and B2 controls.")
