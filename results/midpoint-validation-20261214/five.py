"""Post-hoc cost and rank check for the second pass on only the five retained turns on Windows."""
from score import here,read,sha,write,data,base,src,mid,keep,live,proof,lock,os,sys,time,tempfile
assert read(lock)["files"]==proof()
assert sha(data/"unseen.json")==read(lock)["inputs"]["unseen"]
assert sha(here/"unseen-scores.json")=="5dce6f4756e410695785464796773b8471f768b1d2a12890690e4364b16cf434"
import torch,transformers
assert '4060' in torch.cuda.get_device_name()
with tempfile.TemporaryDirectory() as tmp:
    os.environ.update(SEMANTIC_DB=tmp+"/unused.sqlite",SEMANTIC_STORE_ID="midpoint-five",SEMANTIC_DEVICE="cuda",
        SEMANTIC_JUDGE_MODEL=str(base),SEMANTIC_JUDGE_ADAPTER=str(live),SEMANTIC_KEEP_ADAPTER=str(keep))
    sys.path.insert(0,str(src))
    import managed_server as server
    server.load_judge()
    assert server.STATE["keep"]
    held=server.STATE["adapters"]
    held.attach("mid",mid)
    rows=[]
    for i,(q,orig) in enumerate(zip(read(data/"unseen.json"),read(here/"unseen-scores.json")["rows"],strict=True)):
        assert orig["id"]==q["id"]
        live_scores=orig["pair"]["judge"]["scores"]
        idx=sorted(range(20),key=live_scores.__getitem__,reverse=True)[:5]
        docs=[q["docs"][j] for j in idx]
        if i==0:
            held.use("mid")
            for _ in range(3):server.judge_scores(q["q"],docs)
        held.use("judge")
        torch.cuda.synchronize()
        start=time.perf_counter()
        try:
            held.use("mid")
            values=server.judge_scores(q["q"],docs)["strict"]
        finally:held.use("judge")
        torch.cuda.synchronize()
        ms=(time.perf_counter()-start)*1000
        rows.append(dict(id=q["id"],idx=idx,scores=values,ms=round(ms,3)))
    write(here/"five.json",dict(script=sha(here/"five.py"),lock=sha(lock),gpu=torch.cuda.get_device_name(),rows=rows))
    print(sha(here/"five.json"))
