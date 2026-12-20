from report import here,sha,read,timing,Counter,json,csvout,LOCK
import csv
def main(out=here,source=here):
    p=here/"five.json"
    assert sha(p)=="c6e233b9b1aec1ef6253e82f8f521186c13b1d145cad2133d532bc499f49ee5f"
    d=read(p)
    assert d["script"]==sha(here/"five.py") and d["lock"]==LOCK
    with (source/"independent.csv").open(encoding="utf-8-sig") as f:qs=list(csv.DictReader(f))
    with (source/"order.csv").open(encoding="utf-8-sig") as f:prev=list(csv.DictReader(f))
    c=Counter()
    records=[]
    for r,t,q,o in zip(d["rows"],read(here/"candidates.json"),qs,prev,strict=True):
        assert r["id"]==q["id"]==t["id"]==o["id"]
        before=q["judge_top5"].split()
        assert [t["refs"][j] for j in r["idx"]]==before
        after=[before[i] for i in sorted(range(5),key=r["scores"].__getitem__, reverse=True)]
        gold=set(q["gold"].split())
        old,new=[lst[0] in gold for lst in (before,after)]
        c.update(n=1,gained=int(new and not old),lost=int(old and not new),old=int(old),new=int(new),
                 diff_from_cached=int(after!=o["ordered"].split()),hit=int(bool(set(after)&gold)),full=int(gold<=set(after)))
        records.append(dict(id=q["id"],before=" ".join(before),after=" ".join(after),gain=int(new)-int(old),ms=r["ms"]))
    c["timing"]=timing([r["ms"] for r in d["rows"]])
    csvout(out/"five-check.csv",records)
    (out/"five-check.json").write_bytes((json.dumps(c,indent=2)+"\n").encode())
    return c
if __name__=="__main__":print(main())
