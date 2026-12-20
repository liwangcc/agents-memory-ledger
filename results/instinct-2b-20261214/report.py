"""Project the fixed token batches onto IDs and replay the unchanged decision policy."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/"instinct-dev-20261214"))
import analyze as a
from analyze import x
from v4_data import file_sha
from collections import Counter

def project(rec,merged=False):
    m=rec["meta"]
    assert m["weight"]=="9d1a9edc371dd1dd1b067c1302c99122b70132cb1e7d7db029047508c8028a26"
    assert m["data"]=="8156eaa04e9d068cd06cbb0891d55037bbdf57f48e99d5a90b8f125bc07e49de"
    assert m["kernel"]==file_sha(out/"quant.py") and m["script"]==file_sha(out/"measure.py")
    assert m["parameter_count"]==1881825088 and m["eligible"]==1371537408
    assert m["projections"]==(0 if m["bits"]==16 else 150)
    if m["bits"]!=16:assert max(m["kernel_check"])<.015
    def score(v):
        assert len(v)==8 and np.isfinite(v).all()
        return a.gap(v,merged)
    ans=dict(jdev={},sdev={},internal={})
    want={str(i) for i in range(346) if not m["quick"] or i<65 or 258<=i<283}
    assert set(rec["groups"])==want
    assert set(rec["ms"])=={i for i in want if x.bundles[int(i)][1]}
    for i,group in rec["groups"].items():
        k,keys,_=x.bundles[int(i)]
        ans["jdev" if int(i)<258 else "sdev"][k]={d:score(logits) for d,logits in zip(keys,group,strict=True)}
    if not m["quick"]:
        ans["internal"]={r[0]:score(v) for r,v in zip(x.rows,rec["internal"],strict=True)}
    return ans

def timing(rec):
    m=rec["meta"]
    out=dict(resident_mib=m["bytes"]/2**20,peak_mib=m["peak_mib"],query_mib=m["query_peak_mib"],
             setup_mib=m["startup_peak_mib"],seconds=m["elapsed"])
    for key,group in (("J",True),("S",False)):
        times=[v for k,v in rec["ms"].items() if (int(k)<258)==group]
        assert min(times)>0 and np.isfinite(times).all()
        out[key]=dict(n=len(times),p50=float(np.median(times)),p95=float(np.quantile(times,.95)))
    return out

def delta(baseline,current):
    change={}
    for split,rows in a.dev_splits.items():
        idx=[r for r in rows if r["key"] in current[split]]
        traces=[{},{}]
        for scores,trace in zip((baseline,current),traces):
            a.stats(idx,scores[split],trace)
        outcomes=Counter()
        records=[]
        for r in idx:
            k=r["key"]
            old,new=[t[k]["full"] for t in traces]
            target=set(r["targets"])
            was,now=set(old[:5])&target,set(new[:5])&target
            w,n=set(old)-target,set(new)-target
            outcomes.update(rows=1,changed_list=int(old!=new),changed_set=int(set(old)!=set(new)),
                lost_hit=int(bool(was) and not now),gained_hit=int(bool(now) and not was),
                lost_goals=len(was-now),gained_goals=len(now-was),
                new_empty_noise=int(not target and not w and bool(n)),removed_empty_noise=int(not target and not n and bool(w)),
                added_wrong=len(n-w),removed_wrong=len(w-n))
            if set(old)!=set(new):
                records.append(dict(key=k,added=sorted(set(new)-set(old)),removed=sorted(set(old)-set(new))))
        change[split]=dict(total=dict(outcomes),questions=records)
    v=[]
    for split in ("jdev","sdev"):
        for k,s in current[split].items():
            v.extend((baseline[split][k][d],val) for d,val in s.items())
    v.extend((baseline["internal"][d],val) for d,val in current["internal"].items())
    z=np.array(v)
    diff=np.abs(z[:,0]-z[:,1])
    change["strict"]=dict(n=len(v),mae=float(diff.mean()),p95=float(np.quantile(diff,.95)),
        maximum=float(max(diff)),raw_sign_flip=int(sum((z[:,0]>=0)!=(z[:,1]>=0))))
    return change

def main():
    assert file_sha(x.out/"report.json")=="d2c78554501dec42f1a2500d10ef23436c6aab7af484d8dcbbfa9bf99775fade"
    prior=x.load(x.out/"report.json")
    arms={k:prior['arms'][k] for k in ("live","B2-2","instinct","merged")}
    res=dict(arms=arms,timing={},delta={},receipt_sha256={},inputs_sha=x.text_sha,
             analysis_sha256=file_sha(x.out/"analyze.py"),policy=x.lock["policy"])
    all_scores={}
    for path in sorted(out.glob("*-*.json")):
        if not path.name.startswith(("3080-","4060-","win-")):continue
        tag=path.stem
        rec=x.load(path)
        assert int(tag.split("-")[1])==rec["meta"]["bits"]
        assert ("3080" if tag.startswith("3080") else "4060") in rec["meta"]["gpu"]
        assert tag.startswith("win")==rec["meta"]["quick"]
        res["receipt_sha256"][path.name]=file_sha(path)
        res["timing"][tag]=timing(rec)
        for merged in [False,True]:
            name=tag+("-merged" if merged else "")
            curr=project(rec,merged)
            all_scores[name]=curr
            if rec["meta"]["quick"]:continue
            arms[name]=a.details(curr)
            val=arms[name]
            j=val["jdev"]["default"]
            s=val["sdev"]["default"]
            print(name,round(val["old_loss"],6),[j[k] for k in "HWZME"],[s[k] for k in "HWZME"],
                  val["upper"]["W25_Z10"],flush=True)
    for left,right in [("3080-16","3080-8"),("3080-16","3080-4"),("3080-4","4060-4"),
                       ("3080-8","4060-8"),("4060-4","win-4"),("3080-8","win-8"),
                       ("4060-8","win-8"),("3080-16","4060-16")]:
        for suffix in ("","-merged"):
            k,v=left+suffix,right+suffix
            if k in all_scores and v in all_scores:
                res["delta"][k+" to "+v]=delta(all_scores[k],all_scores[v])
    (out/"report.json").write_bytes((json.dumps(res,indent=2,allow_nan=False)+"\n").encode())
if __name__=="__main__":main()
