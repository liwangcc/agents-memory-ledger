"""Post-hoc ordering only. Do not change the original five members or recompute the score for smaller batches."""
from report import receipt,read,here,Counter,defaultdict,csvout,json
import csv
def main(out=here,source=here):
    rows,_=receipt("unseen")
    with (source/"independent.csv").open(encoding="utf-8-sig") as f:ref=list(csv.DictReader(f))
    groups=defaultdict(Counter)
    details=[]
    for r,c,q in zip(rows,read(here/"candidates.json"),ref,strict=True):
        assert r["id"]==q["id"]==c["id"]
        live=q["judge_top5"].split()
        mid=q["mid_top5"].split()
        gold=set(q["gold"].split())
        vals=dict(zip(c["refs"],r["pair"]["mid"]["scores"],strict=True))
        order=sorted(live,key=vals.__getitem__,reverse=True)
        assert set(order)==set(live) and len(order)==5
        d=Counter(n=1,order_changed=int(order!=live),hit=int(bool(gold.intersection(order))),full=int(gold<=set(order)))
        for label,items in [("live",live),("mid",mid),("order",order)]:
            d[label]=int(items[0] in gold)
            d[label+"_rr5"]=next((1/i for i,k in enumerate(items,1) if k in gold),0)
        d.update(gained=int(d["order"]>d["live"]),lost=int(d["order"]<d["live"]))
        for kind in (q["kind"],"all"):groups[kind].update(d)
        details.append(dict(id=r["id"],kind=q["kind"],live=" ".join(live),ordered=" ".join(order),
                            live_hit1=d["live"],ordered_hit1=d["order"],mid_hit1=d["mid"]))
    for c in groups.values():
        for k in ["live_rr5","mid_rr5","order_rr5"]:c[k]/=c["n"]
    csvout(out/"order.csv",details)
    (out/"order.json").write_bytes((json.dumps(groups,indent=2)+"\n").encode())
    return groups
if __name__=="__main__":print(main()["all"])
