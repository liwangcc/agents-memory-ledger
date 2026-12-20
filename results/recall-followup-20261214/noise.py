"""Explore the display errors of the half-rate second epoch without changing any selection."""
from half_report import here,a,x,Counter,math,csv,json
def main(out=here):
    half=x.load(here/"half-4060/selection/epoch-2.json")
    base=a.archived
    blend={"internal":{k:(v+half["internal"][k])/2 for k,v in base["internal"].items()}}
    for k in ("jdev","sdev"):
        blend[k]={q:{d:(v+half[k][q][d])/2 for d,v in docs.items()} for q,docs in base[k].items()}
    models=[base,half,blend]
    rows=[]
    stats={}
    for label,qs in a.dev_splits.items():
        transcripts=[{} for _ in models]
        metrics=[a.stats(qs,m[label],tr) for m,tr in zip(models,transcripts,strict=True)]
        gr=Counter()
        for q in qs:
            k=q["key"]
            tg=set(q["targets"])
            before,after,pool=[set(t[k]["full"])-tg for t in transcripts]
            gr.update(before=len(before),after=len(after),shared=len(before&after),removed=len(before-after),
                      added=len(after-before),new_empty=int(not tg and bool(after) and not before),
                      repaired_empty=int(not tg and bool(before) and not after))
            for d in q["docs"]:
                fid=d["key"]
                if fid not in before|after:continue
                values=[m[label][k][fid] for m in models]
                props=[a.rule.probability(v,d["words"],d["rank"]==0) for v in values]
                kind="new" if fid not in before else "removed" if fid not in after else "shared"
                if kind=="new":
                    gr.update(new_closest=int(d["rank"]==0),new_negative_score=int(values[1]<0),
                              new_zh=int(a.lang[k]=="zh"),new_on_empty=int(not tg))
                rows.append(dict(split=label,query=k,doc=fid,lang=a.lang[k],kind=kind,empty=not tg,rank=d["rank"],
                                 words=d["words"],live=values[0],half=values[1],blend=values[2],
                                 live_p=props[0],half_p=props[1],blend_p=props[2],blend_shown=fid in pool))
        assert (gr["before"],gr["after"])==(metrics[0]["W"],metrics[1]["W"])
        stats[label]=dict(counts=gr,metrics=dict(zip(["live","half","mean"],metrics,strict=True)))
    stats["mean_old_loss"]=math.fsum(math.log1p(math.exp((1-2*y)*blend["internal"][k])) for k,y in a.old.items())/len(a.old)
    with (out/"noise.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (out/"noise.json").write_bytes((json.dumps(stats,indent=2)+"\n").encode())
    return stats
if __name__=="__main__":
    print(main())
