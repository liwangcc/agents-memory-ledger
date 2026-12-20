"""Frozen epoch 2 on the prior 398-query comparison. No labels at inference."""
from val import here,validated,assign,quantize
from prefix import sha,load,save,get_model,batch_ids
from fit import attach
import sys,torch,time
from pathlib import Path
@torch.inference_mode()
def main():
    name=sys.argv[1]
    base=Path(sys.argv[2])
    bits=int(sys.argv[5])
    path=here/'depth-ext-35.json' if name=='2b' else Path(sys.argv[3]).parent/('depth-ext-06.json' if name=='06' else 'depth-ext-35.json')
    assert sha(path)==('6884c79294493a50123941091ed6d2eee68d9331a67b8edd35575a0b1cef441c' if name=='06' else
                       '7bae0238ddf1385f854aba3c03a3cd8a321998cd6348e21ee00a5b52f3224e3e')
    pack=load(path)
    assert len(pack['ids'])==7960
    dest=here/name/f'external-{bits}.json'
    assert not dest.exists()
    net=get_model(base,name)
    if bits==8:assert quantize(net)==150
    state=attach(net.model)
    net.cuda()
    epoch=load(here/'plan.json')['primary_epoch']
    assign(state,validated(name,epoch,'cuda'))
    words=load(here/name/'lock.json')['words']
    rows=[]
    start=time.monotonic()
    for q,key in enumerate(pack['refs']):
        ids,mask=batch_ids(pack,range(q*20,(q+1)*20))
        y=net(input_ids=ids.cuda(),attention_mask=mask,use_cache=False,logits_to_keep=1).logits[:,-1,words].float()
        rows.append(dict(id=key,gap=(y[:,1]-y[:,0]).tolist()))
        if q%100==0:print(name,bits,q,round(time.monotonic()-start,2),flush=True)
    save(dest,dict(bits=bits,gpu=torch.cuda.get_device_name(),epoch=epoch,input=sha(path),plan=sha(here/'plan.json'),
                   adapter=sha(here/name/f'e{epoch}.safetensors'),script=sha(Path(__file__)),rows=rows,
                   seconds=time.monotonic()-start))
    print(name,bits,"external complete",sha(dest))
if __name__=='__main__':main()
