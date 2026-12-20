"""Validate the one-pass, equal-weight parameter midpoint and list all changed decisions."""
from half_report import here, x, a, file_sha, summarize, Counter, csv, json
def main(out=here):
    p=here/"midpoint"
    lock="cb579e809bbd0ed61db8e7dc5330a3301b7398f54e8230f40cfabde191f34d59"
    registration=x.load(p/"inputs.json",lock)
    assert registration["live"]==file_sha(x.root/"models/recall-lora/adapter.safetensors")
    assert registration["half"]==file_sha(here/"half-4060/epoch-2/adapter_model.safetensors")
    assert registration["script"]==file_sha(here/"blend.py") and registration["scale"]==[.5,.5]
    assert all(file_sha(p/k)==v for k,v in registration["files"].items())
    arm=x.load(p/"scores.json","14e5b1824d831f2478578ca783917530fd622c25c212f38fa3cac1ab384d19a4")
    assert arm["lock"]==lock
    d=summarize("midpoint",arm)
    changes=[]
    for ss,rows in a.dev_splits.items():
        live,mid={},{}
        a.stats(rows,a.archived[ss],live)
        a.stats(rows,arm[ss],mid)
        assert mid==arm["receipts" if ss=="jdev" else "s_receipts"]
        summary=Counter()
        for row in rows:
            k,t=row["key"],set(row["targets"])
            if live[k]==mid[k]:continue
            b,n=live[k]["full"],mid[k]["full"]
            diffs={}
            for flag,fn in [("H",lambda y:bool(t.intersection(y[:5]))),
                            ("E",lambda y:t<=set(y[:5]) and not set(y)-t),
                            ("M",lambda y:len(t)>1 and t<=set(y[:5])),
                            ("Z",lambda y:not t and bool(y))]:
                diffs[flag]=int(fn(n))-int(fn(b))
                summary[flag+"_up"]+=int(diffs[flag]>0)
                summary[flag+"_down"]+=int(diffs[flag]<0)
            changes.append(dict(split=ss,key=k,lang=a.lang[k],target=" ".join(sorted(t)),live=" ".join(b),
                midpoint=" ".join(n),before_ptr=" ".join(live[k]["pointers"]),after_ptr=" ".join(mid[k]["pointers"]),**diffs))
        d[ss]["changes"]=summary
    with (out/"midpoint-changes.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(changes[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(changes)
    (out/"midpoint-report.json").write_bytes((json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())
    return d
if __name__=="__main__":
    v=main()
    print(v["same_query"],v["jdev"]["languages"]["zh"],v["jdev"]["changes"],v["sdev"]["changes"])
