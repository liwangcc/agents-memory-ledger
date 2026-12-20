"""Check the actual shipped 4 GiB path on the full development set on the Windows 4060."""
from pathlib import Path
import sys,os,json,hashlib,time,tempfile
here=Path(__file__).resolve().parent
old=here.parent/'recall-depth-20261215'
src=here.parents[1]/'src/agents_memory_ledger/engine/semantic'
assets=Path(os.environ['LOCALAPPDATA'])/'ledger-eval'
sys.path[:0]=[str(src),str(old)]
from prefix import torch,transformers,sha,batch_ids,read_data,load,save
from val import batches
import instinct
from safetensors.torch import load_file

@torch.inference_mode()
def main():
    d,e=map(int,sys.argv[1:3])
    loc=(old if d==4 else here)/'2b'
    reg=load(loc/f'e{e}.json')
    path=loc/f'e{e}.safetensors'
    assert reg['sha256']==sha(path) and reg['lock']==sha(loc/'lock.json') and reg['n']==29265
    assert d in (4,24) and e in (1,2,3)
    dest=here/f'windows-{d}-e{e}.json'
    assert not dest.exists()
    torch.cuda.set_per_process_memory_fraction(2900*2**20/torch.cuda.get_device_properties(0).total_memory)
    profile='instinct-2b-int8'
    data=read_data(assets/'compare-2b-20261214','2b','dev')
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(SEMANTIC_DB=tmp+'/test.db',SEMANTIC_STORE_ID='development',SEMANTIC_JUDGE_PROFILE=profile)
        import managed_server
        # Test candidate artifacts only in this process, after verifying the training receipt.
        instinct._ADAPTERS[reg['sha256']]=d
        _,model,yes,no,dev=instinct.judge(profile,assets/'instinct-2b-37e8252',path)
        window=instinct.BATCH[profile]
        print('ready',d,e)
        start=time.monotonic()
        results=[]
        for t,b in enumerate(batches(data)):
            ids,mask=batch_ids(data,b)
            enc=dict(input_ids=ids,attention_mask=mask)
            y=managed_server._last_logits(model,enc,dev,window)
            results.append(y[:,yes]-y[:,no])
            if t%100==0:
                print('batch',t,round(time.monotonic()-start,1))
        out=torch.cat(results)
        assert len(results)==513 and out.shape==(5739,) and torch.isfinite(out).all()
        save(dest,dict(adapter=sha(path),depth=d,epoch=e,profile=profile,window=window,gpu=torch.cuda.get_device_name(),
             code={p.name:sha(p) for p in (Path(__file__),src/'managed_server.py',src/'instinct.py')},
             versions=[torch.__version__,transformers.__version__],seconds=time.monotonic()-start,scores=out.tolist()))
        print('complete',dest)
if __name__=='__main__':main()
