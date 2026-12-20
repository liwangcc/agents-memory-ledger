"""Locked, offline judge comparison. Same base, paired randomized order. No answer labels."""
from pathlib import Path
import os,sys,hashlib,json,time,random,math,tempfile,platform
os.environ.update(OMP_NUM_THREADS="4",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",HF_HUB_DISABLE_PROGRESS_BARS="1")
here=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,d):
    with p.open("xb") as f:f.write((json.dumps(d,allow_nan=False,separators=(",",":"))+"\n").encode())
def files():
    if os.name=="nt":
        repo=here.parents[1]
        return (repo/"src/agents_memory_ledger/engine/semantic",repo.parent/"hermes-optimization/vendor/models/qwen3-reranker-0.6b",
            repo/"models",here.parent/"recall-followup-20261214/midpoint",Path(os.environ["LOCALAPPDATA"])/"ledger-eval"/here.name)
    prev=Path("/mnt/d/ledger-dates-1214-lr1")
    return prev/"agents_memory_ledger/engine/semantic",Path("/mnt/d/aiproject/agents-memory-ledger-models/qwen3-base"),prev/"models",here/"model",here
src,base,models,mid,data=files()
live=models/"recall-lora/adapter.safetensors"
keep=models/"keep-lora"
lock=here/"lock.json"
def proof():
    pairs={k:sha(p) for k,p in dict(server=src/"managed_server.py",shared=src/"shared_base.py",prompt=src/"reranker_prompt.py",
        live=live,keep=keep/"adapter_model.safetensors",keep_cfg=keep/"adapter_config.json",mid=mid/"adapter_model.safetensors",
        cfg=mid/"adapter_config.json",runner=Path(__file__)).items()}
    assert pairs["live"]=="5cbe35ca4e4d38bc4dcbdfc607f1e7b8d12d59f9b73cde74e7eef1569e12bde8"
    assert pairs["mid"]=="5c5bb85192ce2c91e0cc8f8a0767fd6e8c9a4dce00edd216f300d053724a5c13"
    return pairs
def register():
    write(lock,dict(files=proof(),prepare=sha(here/"prepare.py"),inputs={s:sha(data/f"{s}.json") for s in ("native","unseen")},
        candidates=sha(here/"candidates.json"),seed=77,
        primary="398 untouched LongMemEval-S IDs. Top five contains a labeled turn. Paired gains and losses. BM25 20 turns both roles, stable ties.",
        secondary="First, all in five, MRR, mean annotated-turn recall, by type. No answer accuracy. No blind gate.",
        native="Frozen J/S candidates, actual Windows strict scoring, reminder switching and peak CUDA memory.",
        decision="No promotion. Require no drop in primary hit count or all-in-five, identical reminder outputs for further release consideration. No fitting."))
    print(sha(lock))
def run(split,digest):
    assert sha(lock)==digest
    spec=read(lock)
    assert spec["files"]==proof()
    infile=data/(split+".json")
    assert sha(infile)==spec["inputs"][split]
    qs=read(infile)
    assert len(qs)==(346 if split=="native" else 398)
    import torch,transformers
    assert ("4060" if split=="native" else "3080") in torch.cuda.get_device_name()
    sys.path.insert(0,str(src))
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(SEMANTIC_DB=tmp+"/unused.sqlite",SEMANTIC_STORE_ID="midpoint-test",SEMANTIC_DEVICE="cuda",
            SEMANTIC_JUDGE_MODEL=str(base),SEMANTIC_JUDGE_ADAPTER=str(live),SEMANTIC_KEEP_ADAPTER=str(keep))
        import managed_server as server
        server.load_judge()
        assert server.STATE["keep"] and server.STATE["judge"][-1]=="cuda"
        held=server.STATE["adapters"]
        torch.cuda.synchronize()
        resident=torch.cuda.memory_allocated()
        held.attach("mid",mid)
        torch.cuda.synchronize()
        extra=torch.cuda.memory_allocated()-resident
        torch.cuda.reset_peak_memory_stats()
        def judge(arm,row):
            held.use(arm)
            return server.judge_scores(row["q"],row["docs"])["strict"] if row["docs"] else []
        def remind(text):
            try:return server.keep_scores(text,"keep")
            finally:held.use("judge")
        rng=random.Random(spec["seed"])
        for q in qs[:4]:
            for a in ("judge","mid"):judge(a,q)
        rows=[]
        for i,q in enumerate(qs):
            arms=["judge","mid"]
            rng.shuffle(arms)
            pair={}
            for arm in arms:
                torch.cuda.synchronize()
                t=time.perf_counter()
                scores=judge(arm,q)
                torch.cuda.synchronize()
                ms=(time.perf_counter()-t)*1000
                assert len(scores)==len(q["docs"]) and all(map(math.isfinite,scores))
                item=dict(ms=round(ms,3),scores=scores)
                if split=="native" and i%8==0 or i%40==0:
                    item["keep"]=remind([r["q"] for r in qs[i:i+4]])
                    assert judge(arm,q)==scores
                pair[arm]=item
            assert pair["judge"].get("keep")==pair["mid"].get("keep")
            rows.append(dict(id=q["id"],pair=pair))
            if i%50==0:print(split,i,flush=True)
        out=here/(split+"-scores.json")
        write(out,dict(lock=digest,split=split,gpu=torch.cuda.get_device_name(),platform=platform.system(),
            versions=[torch.__version__,transformers.__version__,platform.python_version()],resident=resident,extra=extra,
            peak=torch.cuda.max_memory_allocated(),rows=rows))
        print(sha(out))
if __name__=="__main__":
    if sys.argv[1]=="register":register()
    else:run(*sys.argv[1:])
