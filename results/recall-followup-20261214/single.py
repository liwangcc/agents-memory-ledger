"""Exploratory off-line replay. Only suppress hop two when narrow would turn an empty response into one note."""
from date_report import *

def main(dataset, out=here):
    cache, _ = caches()
    data=source(dataset)
    ref=read(here/"date-report.json")["totals"]["base"]
    c, deltas=Counter(),Counter()
    events=[]
    for i,sample in enumerate(data):
        for q,row,facts,p in check(i,prepare(sample)):
            if p is None:
                continue
            n=row["arms"]["narrow"]
            ids=n["first"]
            assert not row["arms"]["base"]["shown"] and len(ids)==1
            adv=q["category"]==5
            ev=set(q["gold"])
            qa=sample["qa"][int(q["id"])]
            before,after=[answer(q,qa,facts,x,cache) for x in [[],ids]]
            reader_delta(deltas,before,after,adv)
            hit=bool(ev.intersection(ids))
            if adv:
                c.update(adv=1)
            else:
                assert ev
                c.update(valid=1,hit=int(hit),complete=int(ev==set(ids)),extra_after_second_hop=len(n["extra"]),
                         second_hop_hits=int(not hit and bool(ev.intersection(n["extra"]))))
            events.append(dict(index=i,qid=q["id"],category=q["category"],candidate=ids[0],p=p,
                               label=int(hit) if not adv else None,hop=" ".join(n["extra"]),
                               before_refused=before[1],after_refused=after[1],after_key=after[0],
                               before_f1=before[2],after_f1=after[2]))
    assert c["valid"]+c["adv"]==len(events)
    for m in ["f1","benchmark_f1"]:
        deltas[m+"_pct_bounds"]=[100*deltas["answer_"+m+"_"+b]/1540 for b in ("min","max")]
    summary=dict(changes=c,reader=deltas,hit=ref["hit"]+c["hit"],empty=ref["empty"]-c["valid"],
                 complete=ref["complete"]+c["complete"],adv_nonempty=ref["adv_nonempty"]+c["adv"],
                 precision=100*(ref["matched"]+c["hit"])/(ref["count"]+c["valid"]))
    write_csv(out/"single-rows.csv",events)
    (out/"single-report.json").write_bytes((json.dumps(summary,indent=2)+"\n").encode())
    return summary
if __name__=="__main__":
    print(json.dumps(main(sys.argv[1])))
