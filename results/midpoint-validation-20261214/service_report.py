from report import here,repo,sha,read,Counter,csvout,timing,json
from make_http import make,build
def main(out=here):
    assert sha(here/"service-lock.json")=="40defaac64b7e4d056f81423003c7cf4c5e51d711da1a59185f1881aac983081"
    reg=read(here/"service-lock.json")
    assert all(sha(here/k)==v for k,v in reg["files"].items())
    assert read(here/"fixtures.json")==build()
    assert (here/"http_check.py").read_bytes()==(here/"http_template.txt").read_text(encoding="utf8").replace("# HTTP_HELPERS",make()).encode()
    allrows=[]
    results={}
    for code,digest in reg["source"].items():
        p=repo/f"benchmarks/synthetic-{code}.json"
        assert sha(p)==digest
        qs=read(p)["queries"]
        for source in ["explicit","person"]:
            for arm in ["live","mid"]:
                v=read(here/f"http-{code}-{arm}.json")
                assert v["arm"]==arm and v["fixture"]==code and v["lock"]==sha(here/"service-lock.json")
                c=Counter()
                times=[]
                for q,r in zip(qs,v["data"][source],strict=True):
                    assert r["qid"]==q["id"]
                    t=set(q["targets"])
                    shown=set(r["shown"])
                    top=set(r["shown"][:5])
                    ptr=set(r["ptr"])
                    c.update(n=1,positive=int(bool(t)),multi=int(len(t)>1),hit=int(bool(t&top)),
                             complete_multi=int(len(t)>1 and t<=top),exact=int(t<=top and shown<=t),
                             wrong=len(shown-t),disturbed=int(not t and bool(shown)),pointer_wrong=len(ptr-t),
                             disturbed_any=int(not t and bool(shown|ptr)),ran=int(r["stage"]=="ran"))
                    times.append(r["ms"])
                    allrows.append(dict(fixture=code,source=source,arm=arm,id=q["id"],targets=" ".join(sorted(t)),
                                        shown=" ".join(r["shown"]),pointers=" ".join(r["ptr"]),stage=r["stage"],ms=r["ms"]))
                results[f"{code}/{source}/{arm}"]=dict(c,timing=timing(times))
    csvout(out/"service.csv",allrows)
    (out/"service.json").write_bytes((json.dumps(results,indent=2)+"\n").encode())
    return results
if __name__=="__main__":
    for k,v in main().items():print(k,[v[z] for z in "n positive multi hit complete_multi exact wrong disturbed pointer_wrong disturbed_any ran timing".split()])
