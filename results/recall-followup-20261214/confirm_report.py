"""Audit the independent 192 synthetic probes and the second run on the 240 date queries."""
from date_report import *
from challenge import build

REG="518e81d8672e118a7ce9c11fa350c341e3eb6f7195e14ec105afa20e4696538a"

def main(dataset,out=here):
    reg=read(here/"confirm-lock.json")
    assert sha(here/"confirm-lock.json")==REG and reg["parent"]==LOCK
    assert all(sha(here/name)==v for name,v in reg["files"].items())
    assert sha(here/"answers.json")==reg["labels"]
    ch,labels=build()
    assert ch==read(here/"challenge.json") and labels==read(here/"answers.json")
    results,types=defaultdict(Counter),defaultdict(Counter)
    detail=[]
    times=defaultdict(list)
    for i,sample in enumerate(source(dataset)+[None]):
        syn=i==10
        if syn:
            queries=ch["queries"]
        else:
            queries=[q for q in prepare(sample)["queries"] if parse(q["text"])]
            prev={r["qid"]:r["arms"] for r in read(here/f"paired/{i}.json")["rows"] if r["eligible"]}
        packet=read(here/f"confirmed/{i}.json")
        assert packet["lock"]==REG and packet["index"]==i
        for n,(q,row) in enumerate(zip(queries,packet["rows"],strict=True)):
            qi=q["id"]
            assert row["qid"]==qi and row["push"]==(n==0 or syn and n%8==0)
            b,r=row["pair"]["base"],row["pair"]["narrow"]
            assert all(b[k]==r[k] for k in ("ptr","orig","stage","read"))
            assert b["first"]==b["orig"] and b["shown"]==b["first"]+b["extra"]
            assert r["shown"]==r["first"]+r["extra"]
            before,after=b["shown"][:5],r["shown"][:5]
            changed=before!=after
            if changed:
                assert r["skip_extra"] and not before and after==b["ptr"][:1] and r["eligible"]
            else:
                assert b["shown"]==r["shown"] and b["pointers"]==r["pointers"]
            base=Counter(total=1,changed=int(changed),push_queries=int(row["push"]))
            if syn:
                kind=qi.split("/")[0]
                ev=set(labels[qi])
                base.update(positive=int(bool(ev)),negative=int(not ev))
            else:
                kind="adv" if q["category"]==5 else "dated"
                ev=set(q["gold"]) if kind!="adv" else set()
                prior=prev.pop(qi)
                ref=prior["base"]
                expected=prior["narrow"]["first"] if prior["narrow"].get("eligible") else ref["shown"]
                base.update(baseline_identical=int(b["shown"]==ref["shown"]),single_identical=int(r["shown"]==expected),
                            read_identical=int(b["read"]==ref["read"]),changed_same=int(changed==(ref["shown"]!=expected)))
                times["base"].append(b["ms"])
                times["single"].append(r["ms"])
                times["paired_difference"].append(round(r["ms"]-b["ms"],3))
            for name,shown in (("base",before),("single",after)):
                base[name+"_hit"]+=int(bool(ev.intersection(shown)))
                base[name+"_nonempty"]+=int(bool(shown))
                base[name+"_negative_nonempty"]+=int(not ev and bool(shown))
                base[name+"_unmarked"]+=len(set(shown)-ev)
            results["challenge" if syn else "rerun"].update(base)
            types[kind].update(base)
            detail.append(dict(index=i,qid=qi,kind=kind,changed=changed,labels=" ".join(sorted(ev)),old=" ".join(before),
                               single=" ".join(after),old_ms=b["ms"],single_ms=r["ms"]))
        if not syn:assert not prev
    assert results["challenge"]["total"]==192 and results["rerun"]["total"]==240
    report=dict(totals=results,groups=types,timing={k:timing(v) for k,v in times.items()})
    write_csv(out/"confirmed.csv",detail)
    (out/"confirm-report.json").write_bytes((json.dumps(report,indent=2)+"\n").encode())
    return report
if __name__=="__main__":
    print(json.dumps(main(sys.argv[1])))
