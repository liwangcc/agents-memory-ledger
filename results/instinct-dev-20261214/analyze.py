"""CPU replay. Fixed project policy first, then explicitly exploratory alternatives."""
from collections import Counter
import math
import json
import sys
from unittest.mock import patch

import numpy as np

import inputs as x
sys.path[:0]=[str(x.root/"src"),str(x.out.parent/"recall-audit-20261214")]
from dev import replay,rule,affine
from scenario_b2 import s_metrics
from scenario_select import j_metrics,contrast
from v4_data import file_sha
from task_recall import lines,sha

assert (rule.KEEP,rule.ADD)==(.2,.2)
prior=x.load(x.b2.parent/"b1/selection-lock-r2.json")
archived=dict(internal=x.load(x.b1/"live-dev.json",prior["baseline_sha256"])["scores"],
              jdev={r["key"]:{d["key"]:d["A"] for d in r["docs"]} for r in x.j},
              sdev=x.load(x.b2/"live-4060.json")["scores"])
verdict=x.load(x.run/"selection/selection.json")
epoch2=x.load(x.run/"selection/epoch-2.json",verdict["results"][1]["detail_sha256"])
decisions=x.load(x.b2/"sealed/manifest.json")
assert file_sha(x.b2/"sealed/rows.jsonl")==decisions["files"]["rows.jsonl"]
lang={r["key"]:r["key"].split("|")[1] for r in x.j}
lang.update({r["scenario_id"]+"/"+q["query_id"]:q["lang"] for r in x.lines(x.b2/"sealed/rows.jsonl")
             for q in r["queries"]})
dev_splits={"jdev":x.j,"sdev":x.s}
old={key:y for key,y,_,_ in x.rows if key.startswith("lib_")}
assert len(old)==2592 and sum(old.values())==87
by_label={k:{r[k]:r for r in x.v2} for k in ("yes","no")}
pairs=[[f"task-v2/{by_label[k][q]['id']}/{k}" for k in ("yes","no")]
       for q in sorted(by_label["yes"].keys() & by_label["no"].keys())]
assert len(pairs)==68 and sha(lines(pairs))==x.lock["c68_pair_ids"]
docs=[[f"task-v2/{r['id']}/{k}" for k in ("yes","no")] for r in x.v2]
lost=x.load(x.run/"selection/development-deltas.json")["epochs"][1]["lost_vs_live"]
assert len(lost)==15


def gap(v,merged):
    n=len(v)//2
    if not merged:
        return v[n]-v[0]
    assert n==4
    return float(np.logaddexp.reduce(v[n:])-np.logaddexp.reduce(v[:n]))


def read(raw,merged=False):
    result={"internal":{k:gap(v,merged) for k,v in raw["internal"].items()}}
    for split,rows in dev_splits.items():
        result[split]={k:{fid:gap(v,merged) for fid,v in values.items()} for k,values in raw[split].items()}
    return result


def contrast_stats(values):
    a,b=zip(*values)
    diff=np.subtract(a,b)
    return dict(n=len(a),wins=int(sum(diff>0)),ties=int(sum(diff==0)),median_gap=float(np.median(diff)),
                correct=sum(p>=0>n for p,n in values),both=sum(min(p,n)>=0 for p,n in values),
                neither=sum(max(p,n)<0 for p,n in values))


def ranking(rows,scores,weakest=False):
    values=[]
    for row in rows:
        targets=set(row["targets"])
        if not targets:
            continue
        group=scores[row["key"]]
        positive=[v for key,v in group.items() if key in targets]
        negative=[v for key,v in group.items() if key not in targets]
        assert positive and negative
        values.append(((min if weakest else max)(positive),max(negative)))
    return contrast_stats(values)


def paired(rows,scores,trace,reverse=False):
    sets={}
    for r in rows:
        k=r["key"]
        for d,val in scores[k].items():
            group=(k.split("/")[0],d) if reverse else k
            sets.setdefault(group,([],[]))[int(d not in r["targets"])].append(
                (val,d in trace[k]["full"]))
    comparisons=[(p,n) for good,bad in sets.values() for p in good for n in bad]
    counts=Counter({name:0 for name in ("correct","both","neither","reverse")})
    for (_,pos),(_,neg) in comparisons:
        counts[{(True,False):"correct",(True,True):"both",
                (False,False):"neither",(False,True):"reverse"}[pos,neg]]+=1
    return dict(n=len(comparisons),wins=sum(p[0]>n[0] for p,n in comparisons),
                ties=sum(p[0]==n[0] for p,n in comparisons),shown=dict(counts))


def stats(rows,scores,trace=None):
    return dict(rows=len(rows),positive=sum(bool(r["targets"]) for r in rows),
                multi=sum(len(r["targets"])>1 for r in rows),**replay(rows,scores,trace=trace))


def thresholds(scores):
    # Sort only eligible item probabilities. Keep ties together and check winners
    # against the actual one-hop logic. All fitted values are in-sample upper bounds.
    cuts={.2,0.,1.}
    candidates=[]
    for r in x.j:
        k=r["key"]
        items=[(rule.probability(scores[k][d["key"]],d["words"],d["rank"]==0),d["key"]) for d in r["docs"]
               if d["key"] in r["base"] or r["ask"] and d["addable"]]
        ranked=sorted(items,key=lambda z:-z[0])[:7]
        candidates.append((set(r["targets"]),ranked))
        cuts.update(p for p,_ in ranked)
    options=[]
    for cut in sorted(cuts):
        h=e=m=w=z=0
        for targets,ranked in candidates:
            kept=[k for p,k in ranked if p>=cut]
            top=targets & set(kept[:5])
            wrong=len(kept)-len(set(kept)&targets)
            h+=bool(top)
            m+=len(targets)>1 and targets==top
            e+=targets==top and wrong==0
            w+=wrong
            z+=not targets and wrong>0
        options.append(dict(H=h,E=e,M=m,W=w,Z=z,cut=cut))
    best={}
    for name,wlim,zlim in (("W25",25,123),("Z10",9999,10),("W25_Z10",25,10)):
        row=max((d for d in options if d["W"]<=wlim and d["Z"]<=zlim),
                key=lambda d:(d["H"],d["E"],d["M"],-d["W"],-d["Z"]))
        with patch.object(rule,"KEEP",row["cut"]),patch.object(rule,"ADD",row["cut"]):
            actual=replay(x.j,scores)
        assert all(actual[k]==v for k,v in row.items() if k!="cut")
        best[name]=row
    return best


def details(arm):
    vals=arm["internal"]
    assert set(vals)=={r[0] for r in x.rows} and all(map(math.isfinite,vals.values()))
    metrics=dict(old_loss=math.fsum(math.log1p(math.exp((1-2*y)*vals[k])) for k,y in old.items())/len(old),
                 false_negative=sum(y and vals[k]<0 for k,y in old.items()),
                 false_positive=sum(not y and vals[k]>=0 for k,y in old.items()),
                 same_query=contrast_stats([(vals[p],vals[n]) for p,n in pairs]),
                 same_document=contrast_stats([(vals[p],vals[n]) for p,n in docs]))
    assert contrast(x.v2,vals)["correct"]==metrics["same_query"]["correct"]
    scale,offset=affine(np.array([vals[k] for k in old]),np.array(list(old.values())))
    metrics["internal_calibration"]={"scale":scale,"offset":offset}
    for split,rows in dev_splits.items():
        trace={}
        scores=arm[split]
        assert set(scores)=={r["key"] for r in rows}
        assert all(set(scores[r["key"]])=={d["key"] for d in r["docs"]} for r in rows)
        raw=stats(rows,scores,trace)
        orig,check=(j_metrics if split=="jdev" else s_metrics)(rows,scores)
        assert check==trace and all(raw[k]==v for k,v in orig.items())
        languages={l:stats([r for r in rows if lang[r["key"]]==l],scores)
                   for l in sorted({lang[r["key"]] for r in rows})}
        with patch.object(rule,"probability",lambda value,*_:1/(1+math.exp(-value))), \
                patch.object(rule,"KEEP",.5),patch.object(rule,"ADD",.5):
            raw_half=stats(rows,scores)
        metrics[split]=dict(default=raw,languages=languages,raw_half=raw_half,
                            best_target=ranking(rows,scores),weakest_target=ranking(rows,scores,True),
                            same_query_pairs=paired(rows,scores,trace))
        res=metrics[split]
        empty=[(d["rank"]==0,scores[r["key"]][d["key"]]<0) for r in rows if not r["targets"]
               for d in r["docs"] if d["key"] in trace[r["key"]]["full"]]
        res["empty_bodies"]=dict(total=len(empty),closest=sum(c for c,n in empty),
                                 closest_below_zero=sum(c and n for c,n in empty))
        for label,factor in (("no_closest",0),("half_closest",.5)):
            with patch.object(rule,"_CLOSEST",rule._CLOSEST*factor):
                res[label]=stats(rows,scores)
        cal={k:{d:float(scale*v+offset) for d,v in group.items()} for k,group in scores.items()}
        metrics["internal_calibration"][split]=stats(rows,cal)
        if split=="jdev":
            metrics["locations"]=[dict(key=v["key"],target=v["target"],
                where="full" if v["target"] in trace[v["key"]]["full"][:5] else
                      "tail" if v["target"] in trace[v["key"]]["full"] else
                      "pointer" if v["target"] in trace[v["key"]]["pointers"] else "absent") for v in lost]
            metrics["upper"]=thresholds(scores)
        else:
            metrics[split]["same_doc_pairs"]=paired(rows,scores,trace,True)
            pairs_s=[(scores[r["key"]][d],v) for r in rows for d in r["targets"]
                     for key,v in scores[r["key"]].items() if key not in r["targets"]]
            metrics["same_query_s"]=contrast_stats(pairs_s)
        base_trace={}
        stats(rows,archived[split],base_trace)
        delta=Counter()
        for r in rows:
            k=r["key"]
            t=set(r["targets"])
            a=set(base_trace[k]["full"][:5])&t
            b=set(trace[k]["full"][:5])&t
            delta.update(lost_question=int(bool(a) and not b),gained_question=int(bool(b) and not a),
                         lost_item=len(a-b),gained_item=len(b-a),changed=trace[k]!=base_trace[k])
        metrics[split]["delta_vs_archived"]=dict(delta)
    return metrics


def differences(a,b):
    keys=set(a["internal"])
    out={}
    for section in ("internal","jdev","sdev"):
        if section=="internal":
            diffs=[abs(a[section][k]-b[section][k]) for k in keys]
        else:
            diffs=[abs(v-b[section][k][d]) for k,entries in a[section].items() for d,v in entries.items()]
        out[section]=dict(n=len(diffs),maximum=max(diffs),changed=sum(d!=0 for d in diffs))
    return out


def timing(rec):
    meta=rec["meta"]
    timing={"peak_MiB":meta["peak_MiB"],"versions":meta["versions"]}
    for split,ms in rec["ms"].items():
        values=list(ms.values())
        p50,p95=np.percentile(values,[50,95])
        timing[split]=dict(n=len(ms),p50=p50,p95=p95)
    return timing


if __name__=="__main__":
    arms={"archived":archived,"B2-2":epoch2}
    output={"timings":{},"input_sha256":x.text_sha,"receipts":{}}
    for path in sorted(x.out.glob("*-*.json")):
        if not path.name.startswith(("win-","wsl-")):
            continue
        rec=x.load(path)
        m=rec["meta"]
        assert m["text_sha256"]==x.text_sha and m["script_sha256"]==file_sha(x.out/"score.py")
        assert m["input_script_sha256"]==file_sha(x.out/"inputs.py")
        output["receipts"][path.name]=file_sha(path)
        output["timings"][path.stem]=timing(rec)
        if m["quick"]:
            continue
        assert m["gpu"]==x.lock["scorer"]["device"] and m["versions"]==x.lock["scorer"]["versions"]
        arm=path.stem.split("-",1)[1]
        arms[arm]=read(rec["logits"])
        if arm=="instinct":
            arms["merged"]=read(rec["logits"],True)
            output["padding"]={}
            for merged in (False,True):
                vals=[(gap(a,merged),gap(b,merged)) for k,d,a,b in m["padding_checks"]]
                diffs=[abs(a-b) for a,b in vals]
                output["padding"]["merged" if merged else "single"]=dict(
                    n=len(diffs),median=float(np.median(diffs)),max=max(diffs),
                    flips=sum((a>=0)!=(b>=0) for a,b in vals))
    if "live" in arms:
        output["live_diff"]=differences(arms["live"],archived)
    if "win-instinct" in output["timings"] and "win-live" in output["timings"]:
        output["platform_windows"]={}
        for arm in ("live","instinct"):
            win=x.load(x.out/f"win-{arm}.json")
            linux=x.load(x.out/f"wsl-{arm}.json")
            assert win["meta"]["ids_sha256"]==linux["meta"]["ids_sha256"]
            output["platform_windows"][arm]={}
            for split,table in dev_splits.items():
                scores=read(win["logits"])[split]
                rows=[r for r in table if r["key"] in scores]
                traces=[{},{}]
                for saved,trace in zip((scores,arms[arm][split]),traces):
                    stats(rows,saved,trace)
                output["platform_windows"][arm][split]=dict(
                    n=len(rows),changed_list=sum(traces[0][k]["full"]!=traces[1][k]["full"] for k in scores),
                    changed_set=sum(set(traces[0][k]["full"])!=set(traces[1][k]["full"]) for k in scores),
                    differences=[dict(key=k,doc=d,windows=scores[k][d],wsl=arms[arm][split][k][d])
                                 for k in scores for d in sorted(set(traces[0][k]["full"])^set(traces[1][k]["full"]))])
    output["blends"]={}
    for a,b in (("live","instinct"),("B2-2","instinct"),("live","B2-2")):
        if a in arms and b in arms:
            blend=output["blends"][a+"+"+b]={}
            for split,rows in dev_splits.items():
                vals={k:{d:(v+arms[b][split][k][d])/2 for d,v in group.items()}
                      for k,group in arms[a][split].items()}
                blend[split]=stats(rows,vals)
    output["arms"]={}
    for name,arm in arms.items():
        r=output["arms"][name]=details(arm)
        print(name,round(r["old_loss"],6),r["jdev"]["default"],r["sdev"]["default"],
              r["upper"]["W25_Z10"],r["same_query"],flush=True)
    for split in dev_splits:
        assert all(output["arms"]["archived"][split]["default"][k]==v for k,v in x.lock["live_"+split[0]].items())
    assert output["arms"]["archived"]["sdev"]["same_query_pairs"]["shown"]["correct"]==88
    assert output["arms"]["B2-2"]["sdev"]["same_query_pairs"]["shown"]["correct"]==138
    (x.out/"report.json").write_bytes((json.dumps(output,indent=2,allow_nan=False)+"\n").encode())
