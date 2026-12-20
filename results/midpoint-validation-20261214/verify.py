from prepare import here,repo,previous,local,sha,read,cases,search
from pathlib import Path
import sys,tempfile,json,hashlib
def inventory():
    return {p.name:sha(p) for p in sorted(here.iterdir()) if p.is_file() and p.name!="sha256.json"}
def check(source):
    import report,order,five_report,service_report
    reg=read(here/"lock.json")
    assert sha(previous/"midpoint/adapter_model.safetensors")==reg["files"]["mid"]
    assert sha(repo/"models/recall-lora/adapter.safetensors")==reg["files"]["live"]
    assert sha(repo/"models/keep-lora/adapter_model.safetensors")==reg["files"]["keep"]
    for k,name in [("server","managed_server"),("shared","shared_base"),("prompt","reranker_prompt")]:
        assert sha(repo/f"src/agents_memory_ledger/engine/semantic/{name}.py")==reg["files"][k]
    def hash_input(v):
        return hashlib.sha256((json.dumps(v,ensure_ascii=False,separators=(",",":"))+"\n").encode()).hexdigest()
    x=report.a.x
    js=[dict(id=k,q=qs["q"],docs=[d["doc"] for d in qs["docs"]],refs=docs) for (k,docs,_),qs in zip(x.bundles,x.j+x.s,strict=True)]
    assert hash_input(js)==reg["inputs"]["native"]
    packet=[dict(id=q["question_id"],q=q["question"],**search(q["question"],q["haystack_sessions"],q["haystack_dates"])) for q in cases(source)]
    assert hash_input(packet)==reg["inputs"]["unseen"]
    assert [{k:v for k,v in r.items() if k not in ("q","docs")} for r in packet]==read(here/"candidates.json")
    with tempfile.TemporaryDirectory() as t:
        tmp=Path(t)
        report.main(source,tmp)
        order.main(tmp,tmp)
        five_report.main(tmp,tmp)
        service_report.main(tmp)
        assert len(list(tmp.iterdir()))==9
        for p in tmp.iterdir():assert sha(p)==sha(here/p.name),p.name
    print("Reproduced inputs and 9 reports")
if __name__=="__main__":
    if not __debug__:raise ValueError("Assertions required")
    p=here/"sha256.json"
    if sys.argv[1]=="seal":
        with p.open("xb") as f:f.write((json.dumps(inventory(),indent=2)+"\n").encode())
    else:
        assert read(p)==inventory()
        check(Path(sys.argv[1]))
        assert read(p)==inventory()
        print(len(inventory()),"checksums verified",sha(p))
