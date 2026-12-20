"""Direct validation without any frozen hidden states. Execute after each completed epoch."""
from train24 import attach, here
from prefix import get_model, read_data, batch_ids, load, save, sha
from val import batches, assign
from safetensors.torch import load_file
import os
from pathlib import Path
import torch, sys, time, transformers

@torch.inference_mode()
def main():
    name,base,folder,cache,bits,epoch=sys.argv[1:7]
    bits,epoch=int(bits),float(epoch)
    tag = f'e{int(epoch)}' + ('' if epoch.is_integer() else 'h')
    assert bits==16 and epoch in (.5,1,1.5,2,2.5,3)
    base,folder=Path(base),Path(folder)
    dest=here/name
    lock=load(dest/'lock.json')
    assert name in ('08','2b') and name==lock['name'] and sha(here/'train24.py')==lock['script'] and sha(here/'plan.json')==lock['plan']
    dev=read_data(folder,name,'dev')
    torch.cuda.set_per_process_memory_fraction((5800 if name=='2b' else 3350)*2**20/torch.cuda.get_device_properties(0).total_memory)
    model=get_model(base,name)

    state=attach(model.model)
    model.cuda()
    path=dest/f'{tag}.safetensors'
    receipt=load(path.with_suffix('.json'))
    assert sha(path)==receipt['sha256'] and receipt['lock']==sha(dest/'lock.json')
    assert receipt['epoch']==epoch and receipt['steps']==(1830 if epoch.is_integer() else 915)
    assign(state,load_file(str(path)))
    words=lock["words"]
    assert words==[dev["words"][0],dev["words"][len(dev["words"])//2]]
    def gaps(data,b):
        ids,mask=batch_ids(data,b)
        logits=model(input_ids=ids.cuda(),attention_mask=mask,use_cache=False,logits_to_keep=1).logits[:,-1,words].float()
        return logits[:,1]-logits[:,0]
    rec=dict(bits=bits,epoch=epoch,gpu=torch.cuda.get_device_name(),script=sha(Path(__file__)),
             lock=sha(dest/'lock.json'),plan=sha(here/'plan.json'),versions=[torch.__version__,transformers.__version__],
             adapter=sha(path))
    target=dest/f'val-{bits}-{tag}.json'
    if not target.exists():
        start=time.monotonic()
        result=[]
        for i,b in enumerate(batches(dev)):
            result.append(gaps(dev,b))
            if i%100==0:print(bits,epoch,i,round(time.monotonic()-start,2))
        values=torch.cat(result)
        assert len(result)==513 and values.shape==(5739,) and torch.isfinite(values).all()
        save(target,dict(**rec,batches=513,data=sha(folder/'dev.json'),scores=values.tolist(),seconds=time.monotonic()-start))
        print('done',target)
    target=dest/f'external-{bits}.json'
    if epoch!=load(here/'plan.json')['primary_epoch'] or target.exists():return
    path=(here.parent/'ledger-depth-1215/depth-ext-35.json' if name=='2b' else folder.parent/'depth-ext-35.json')
    assert sha(path)=='7bae0238ddf1385f854aba3c03a3cd8a321998cd6348e21ee00a5b52f3224e3e'
    pack=load(path)
    assert len(pack['ids'])==7960 and len(pack['refs'])==398
    start=time.monotonic()
    rows=[]
    for q,key in enumerate(pack['refs']):
        y=gaps(pack,range(q*20,(q+1)*20))
        assert torch.isfinite(y).all()
        rows.append(dict(id=key,gap=y.tolist()))
        if q%100==0:print('external',bits,q,round(time.monotonic()-start,2))
    save(target,dict(**rec,input=sha(path),rows=rows,seconds=time.monotonic()-start))
    print('done',target)
if __name__=='__main__':main()
