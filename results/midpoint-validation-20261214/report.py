"""Rescore without any model, network or fresh access to training labels."""
from prepare import here,previous,repo,sha,read,cases,local
from collections import Counter,defaultdict
import csv,math,sys,statistics,json
sys.path.insert(0,str(here.parent/"instinct-dev-20261214"))
import analyze as a
LOCK="f28eb55c8becd6d3924cd8398559e53bf6e76e32f0d94a379542a7badf6f2d41"
def csvout(p,rows):
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
def timing(ms):
    return [round(statistics.median(ms),3),sorted(ms)[math.ceil(.95*len(ms))-1]]
def receipt(split):
    lock=read(here/"lock.json")
    assert sha(here/"lock.json")==LOCK and sha(here/"prepare.py")==lock["prepare"]
    assert sha(here/"score.py")==lock["files"]["runner"] and sha(here/"candidates.json")==lock["candidates"]
    p=here/f"{split}-scores.json"
    assert sha(p)==dict(native="2c42642581426c66e5cef1e4a90f1a428523f8dc1c1c246485eea9beb51df1bf",unseen="5dce6f4756e410695785464796773b8471f768b1d2a12890690e4364b16cf434")[split]
    d=read(p)
    assert d["lock"]==LOCK and d["split"]==split
    rows=d.pop("rows")
    d["timing"]={k:timing([r["pair"][k]["ms"] for r in rows if r["pair"][k]["scores"]]) for k in ["judge","mid"]}
    d["n_timed"]=sum(bool(r["pair"]["mid"]["scores"]) for r in rows)
    d["keep"]=0
    for r in rows:
        l,m=[r["pair"][k] for k in ("judge","mid")]
        assert l.get("keep")==m.get("keep")
        d["keep"]+=len(l.get("keep",[]))
    return rows,d
def rank(dataset,out):
    rows,meta=receipt("unseen")
    stats=defaultdict(Counter)
    details=[]
    for q,c,r in zip(cases(here / dataset),read(here/"candidates.json"),rows,strict=True):
        assert q["question_id"]==c["id"]==r["id"]
        gold={f"{i}/{j}" for i,s in enumerate(q["haystack_sessions"]) for j,t in enumerate(s) if t.get("has_answer")}
        docs=c["refs"]
        assert gold and len(set(docs))==len(docs)==20
        row=dict(id=c["id"],kind=q["question_type"],gold=" ".join(sorted(gold)))
        val=Counter(n=1,reachable=int(bool(gold.intersection(docs))),all_reachable=int(gold<=set(docs)))
        for name in ("bm25","judge","mid"):
            indices=range(len(docs))
            if name!="bm25":
                scores=r["pair"][name]["scores"]
                assert len(scores)==len(docs)
                indices=sorted(indices,key=scores.__getitem__,reverse=True)
            ranked=[docs[i] for i in indices]
            top=ranked[:5]
            match=[j+1 for j,id in enumerate(ranked) if id in gold]
            row[name+"_top5"]=" ".join(top)
            row[name+"_ranks"]=" ".join(map(str,match))
            for k,x in dict(top1=int(top[0] in gold),hit=int(bool(gold.intersection(top))),full=int(gold<=set(top)),
                            recall=len(gold.intersection(top))/len(gold),rr=1/match[0] if match else 0).items():
                val[name+"_"+k]=x
        for k in ["top1","hit","full"]:
            diff=val["mid_"+k]-val["judge_"+k]
            val["gain_"+k]=int(diff>0)
            val["loss_"+k]=int(diff<0)
            row[k+"_change"]=diff
        for key in ("all",q["question_type"]):stats[key].update(val)
        details.append(row)
    assert len(details)==398
    for c in stats.values():
        for arm in ("bm25","judge","mid"):
            for metric in ["recall","rr"]:c[arm+"_"+metric]/=c["n"]
        for field in ["hit","full","top1"]:
            x,y=c["gain_"+field],c["loss_"+field]
            c[field+"_paired_p"]=min(1,2*sum(math.comb(x+y,i) for i in range(min(x,y)+1))/2**(x+y))
    csvout(out/"independent.csv",details)
    return dict(metrics=stats,run=meta)
def native(out):
    rows,meta=receipt("native")
    assert len(rows)==346
    details=[]
    old=read(previous/"midpoint/scores.json")
    result={}
    for split,qs in a.dev_splits.items():
        sub=rows[:258] if split=="jdev" else rows[258:]
        result[split]={}
        for k,ref in [("judge",a.archived),("mid",old)]:
            scores={}
            trace,prior={},{}
            for q,r in zip(qs,sub,strict=True):
                assert r["id"]==q["key"]
                scores[r["id"]]={d["key"]:s for d,s in zip(q["docs"],r["pair"][k]["scores"],strict=True)}
            m=a.stats(qs,scores,trace)
            a.stats(qs,ref[split],prior)
            m["vs_wsl_changed"]=sum(prior[t]!=trace[t] for t in prior)
            m["zh"]=a.stats([q for q in qs if a.lang[q["key"]]=="zh"],scores)
            for q in qs:
                key=q["key"]
                if key not in ("household|en|q040","g-047/q1"):continue
                for d in q["docs"]:
                    fid=d["key"]
                    value=scores[key][fid]
                    details.append(dict(arm=k,query=key,doc=fid,target=fid in q["targets"],strict=value,
                        wsl=ref[split][key][fid],p=a.rule.probability(value,d["words"],d["rank"]==0),
                        closest=d["rank"]==0,words=d["words"],full=fid in trace[key]["full"],pointer=fid in trace[key]["pointers"]))
            result[split][k]=m
    csvout(out/"regressions.csv",details)
    return dict(metrics=result,run=meta)
def main(dataset,out=here):
    d=dict(unseen=rank(dataset,out),native=native(out))
    (out/"comparison.json").write_bytes((json.dumps(d,indent=2,sort_keys=True)+"\n").encode())
    return d
if __name__=="__main__":
    v=main(sys.argv[1])
    print(v["unseen"]["metrics"]["all"],v["native"])
