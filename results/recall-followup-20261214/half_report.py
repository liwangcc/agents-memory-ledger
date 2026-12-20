"""Offline independent rescore of the B2 controls and the Instinct 0.8B diagnostic."""
from pathlib import Path
from collections import Counter
from statistics import median
from copy import deepcopy
import csv, hashlib, json, math, sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"instinct-dev-20261214"))
import analyze as a
from analyze import x, file_sha
from scenario_b2 import choose
import make_small
from derive import derive

HALF="cb5084e6323c89d469af391d547b04a7357824807ae8a01b056a51ceac02168f"
SMALL="1888c79911e20e6211707cc66260569ecb6ae4c2552f3f4df5f6590cae1cfc35"
previous = { (r["key"], r["target"]) for r in a.lost }
assert len(previous)==15

def verify_half(run, prior):
    lock=x.load(here/"half-lock.json",HALF)
    for name,digest in lock["files"].items():
        assert file_sha(here/name)==digest
    assert derive()==(here/"control.py").read_bytes()
    assert lock["policy"]==x.lock["policy"]
    assert lock["live_j"]==x.lock["live_j"] and lock["live_s"]==x.lock["live_s"]
    assert lock["hyperparameters"]==prior["hyperparameters"]|dict(lr=1e-4)
    assert lock["inputs"]==prior["data"] and lock["parent"]==prior["lock_sha256"]
    assert lock["reference"]==file_sha(x.run/"manifest.json")
    meta=x.load(run/"manifest.json")
    assert meta["lock_sha256"]==HALF and meta["data"]==lock["inputs"] and meta["seed"]==0
    assert meta["hyperparameters"]==lock["hyperparameters"]
    assert meta["versions"]==prior["versions"] and meta["gpu"]==prior["gpu"]
    assert meta["base_sha256"]==prior["base_sha256"] and meta["prompt_sha256"]==prior["prompt_sha256"]
    return meta

def collect(run, tag, arms):
    prior=x.load(x.run/"manifest.json")
    m=prior if tag=="B2" else verify_half(run,prior)
    dst=run/"selection"
    result=x.load(dst/"selection.json")
    assert result["manifest_sha256"]==file_sha(run/"manifest.json")
    assert result["lock_sha256"]==m["lock_sha256"]
    records=deepcopy(result["results"])
    assert choose(records,x.lock["live_s"])==result["selected_epoch"] and records==result["results"]
    if tag=="half":
        assert result["status"]==("DEV_ONLY" if result["selected_epoch"] else "NO_CANDIDATE")
        if result["selected_epoch"]:
            assert file_sha(dst/"candidate/adapter_model.safetensors")==result["adapter_sha256"]==records[result["selected_epoch"]-1]["adapter_sha256"]
    for entry, rec in zip(m["checkpoints"],records,strict=True):
        epoch=entry["epoch"]
        sub=run/f"epoch-{epoch}"
        assert rec["epoch"]==epoch
        for name,digest in entry["files"].items():
            assert file_sha(sub/name)==digest
        check=entry["consistency"]
        assert check["n"]==100 and check["passed"] and check["max_absolute_difference"]<=.001
        v=x.load(dst/f"epoch-{epoch}.json",rec["detail_sha256"])
        assert v["adapter_sha256"]==entry["files"]["adapter_model.safetensors"]==rec["adapter_sha256"]
        ref=x.load(sub/"internal.json")["reference"]
        assert len(ref)==100 and max(abs(v["internal"][t["id"]]-t["score"]) for t in ref)==rec["cross_host_max"]
        assert sum((v["internal"][t["id"]]>=0)!=(t["score"]>=0) for t in ref)==rec["cross_host_flips"]
        assert a.contrast(x.v2,v["internal"])==rec["contrast"]
        for split,field,fn in [("jdev","receipts",a.j_metrics),("sdev","s_receipts",a.s_metrics)]:
            assert fn(a.dev_splits[split],v[split])==(rec[split],v[field])
        arms[f"{tag}-{epoch}"]=v
    return result

def unpack(logits):
    assert len(logits)==5739 and all(len(t)==8 and all(map(math.isfinite,t)) for t in logits)
    pos=0
    result={"jdev":{},"sdev":{}}
    for i,(key,docs,_) in enumerate(x.bundles):
        result["jdev" if i<258 else "sdev"][key]={d:a.gap(v,False) for d,v in zip(docs,logits[pos:pos+len(docs)],strict=True)}
        pos+=len(docs)
    assert pos==2807
    result["internal"]={r[0]:a.gap(v,False) for r,v in zip(x.rows,logits[pos:],strict=True)}
    return result

def small(arms):
    p=here/"small"
    run=p/"pilot"
    lock=x.load(run/"lock.json",SMALL)
    for name,blob in make_small.create().items():
        assert (p/name).read_bytes()==blob
    origin=x.load(p/"origin.json")
    assert lock["origin"]==origin and file_sha(here/"make_small.py")==origin["derive"]
    assert all(file_sha(make_small.prior/name)==digest for name,digest in origin["source_2b"].items())
    assert file_sha(p/"train-input.json")==file_sha(make_small.prior/"train-input.json")
    for name,digest in lock["files"].items():
        if name not in ("model/config.json","model/model.safetensors.index.json","dev.json"):
            assert file_sha(p/name)==digest
    fit=x.load(run/"fit.json")
    assert fit["lock"]==SMALL and fit["parameters"]==221184
    mask=x.load(p/"features-3080.json")
    assert fit["shards"]=={"3080":mask} and mask["n"]==29265 and mask["script"]==file_sha(p/"features.py")
    assert len(fit["steps"])==3
    for i,step in enumerate(fit["steps"],1):
        assert step["epoch"]==i and step["sha256"]==file_sha(run/f"e{i}.safetensors")
    v=x.load(p/"full.json")
    assert v["bits"]==16 and v["direct_epoch"]==2 and v["gpu"]==lock["gpu"]==mask["gpu"]
    assert v["script"]==file_sha(p/"validate.py") and v["lock"]==SMALL
    assert v["fit"]==file_sha(run/"fit.json") and v["data"]==lock["files"]["dev.json"]
    prev=x.load(x.out/"wsl-instinct.json")
    assert all(prev["meta"][k]==val for k,val in origin["model"].items())
    arms["I4060-0"]=a.read(prev["logits"])
    assert len(v["outputs"])==4
    for e,logits in enumerate(v["outputs"]):
        arms[f"I3080-{e}"]=unpack(logits)
    return a.differences(arms["I4060-0"],arms["I3080-0"])

def loss_parts(arm):
    values=arm["internal"]
    d={}
    for y,cls in [(1,"positive"),(0,"negative")]:
        scores=[values[k] for k,label in a.old.items() if y==label]
        loss=math.fsum(math.log1p(math.exp((1-2*y)*s)) for s in scores)
        d[cls]=dict(n=len(scores),mean=loss/len(scores),contribution=loss/len(a.old),
                    errors=sum((s>=0)!=bool(y) for s in scores))
    return d

def changes(name,arm,split,rows):
    live,current={},{}
    a.stats(rows,a.archived[split],live)
    a.stats(rows,arm[split],current)
    diff=[]
    for r in rows:
        k=r["key"]
        t=set(r["targets"])
        old,new=[set(q[k]["full"][:5])&t for q in (live,current)]
        result=arm[split][k]
        for fid in sorted((old^new)|{d for d in t if (k,d) in previous}):
            where="full" if fid in new else "tail" if fid in current[k]["full"] else "pointer" if fid in current[k]["pointers"] else "absent"
            neg=max(v for d,v in result.items() if d not in t)
            diff.append(dict(model=name,split=split,query=k,target=fid,lang=a.lang[k],
                         change="gained" if fid not in old else "lost" if fid not in new else "kept",
                         lost_by_b2_e2=(k,fid) in previous,where=where,live=a.archived[split][k][fid],
                         strict=result[fid],top_negative=neg,above_all_negatives=result[fid]>neg))
    return diff

def shift(older,newer):
    result={}
    for split,rows in a.dev_splits.items():
        for good in (False,True):
            deltas=[]
            for r in rows:
                if bool(r["targets"])!=good or not r["docs"]:
                    continue
                col=lambda scores:max(v for fid,v in scores[split][r["key"]].items() if (fid in r["targets"])==good)
                deltas.append(col(newer)-col(older))
            result[split+("_target" if good else "_empty")]=dict(n=len(deltas),median=median(deltas),
                up=sum(v>0 for v in deltas),same=deltas.count(0),down=sum(v<0 for v in deltas))
    return result

def summarize(name,arm):
    d=a.details(arm)
    d.pop("internal_calibration")
    d["loss_parts"]=loss_parts(arm)
    assert abs(sum(v["contribution"] for v in d["loss_parts"].values())-d["old_loss"])<1e-12
    d["recovered_15"]=sum(v["where"]=="full" for v in d["locations"])
    j=d["jdev"]["default"]
    s=d["sdev"]["default"]
    d["over"]=[k for k,condition in [("old_dev_loss",d["old_loss"]>x.lock["policy"]["old_loss_max"]),
             ("J-dev noise",j["W"]>x.lock["policy"]["j_wrong_max"]),("S noise",s["W"]>x.lock["live_s"]["W"])] if condition]
    print(name,round(d["old_loss"],6),[j[k] for k in "HWZME"],[s[k] for k in "HWZME"],d["recovered_15"],d["over"])
    return d

def main(out=here):
    arms={"live":a.archived}
    runs={"B2":collect(x.run,"B2",arms),"half":collect(here/"half-4060","half",arms)}
    machines=small(arms)
    results={}
    diffs=[]
    for name,arm in arms.items():
        d=results[name]=summarize(name,arm)
        for split,rows in a.dev_splits.items():
            records=changes(name,arm,split,rows)
            diffs.extend(records)
            for event in ("gained","lost"):
                assert sum(t["change"]==event for t in records)==d[split]["delta_vs_archived"][event+"_item"]
        if name.split("-")[0] in runs:
            tag,e=name.split("-")
            rec=runs[tag]["results"][int(e)-1]
            assert d["over"]==rec["rejected_by"] and abs(d["old_loss"]-rec["old_loss"])<1e-12
    shifts={}
    for tag in ("B2","half","I3080"):
        shifts[tag]={f"{e}-{e+1}":shift(arms[f"{tag}-{e}"],arms[f"{tag}-{e+1}"]) for e in (1,2)}
    report=dict(selection=runs,diagnostics=results,drift=shifts,instinct_host_delta=machines)
    (out/"half-report.json").write_bytes((json.dumps(report,indent=2,allow_nan=False,sort_keys=True)+"\n").encode())
    with (out/"targets.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(diffs[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(diffs)
    return report
if __name__=="__main__":
    main()
