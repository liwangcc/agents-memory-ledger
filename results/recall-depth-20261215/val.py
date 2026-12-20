"""Recompute J, S and internal dev logits in original batch shapes. No development caches used for training."""
from prefix import get_model,read_data,sha,save,load,batch_ids
from fit import attach,split
from safetensors.torch import load_file
from pathlib import Path
import json,gc,sys,time,torch
import transformers
here=Path(__file__).resolve().parent
def quantize(net):
    sys.path.append(str(here.parent/'instinct-2b-20261214'))
    import quant
    assert sha(Path(quant.__file__))=='c82c5983c50273b9d48b7262e42238a159a5b35364135426a97896ae808c2042'
    modules=[(k,m) for k,m in net.named_modules() if isinstance(m,torch.nn.Linear) and k.startswith('model.layers.') and m.out_features>=128]
    with torch.no_grad():
        for k,m in modules:
            net.set_submodule(k,quant.Packed(m.cuda(),8,'unpack'))
            m.cpu()
    return len(modules)
def validated(name,epoch,device):
    dest=here/name
    path=dest/f'e{epoch}.safetensors'
    reg=load(dest/f'e{epoch}.json')
    assert sha(path)==reg['sha256'] and reg['lock']==sha(dest/'lock.json')
    assert reg['n']==29265 and reg['steps']==1830 and reg['epoch']==epoch
    return load_file(str(path),device=device)
@torch.no_grad()
def assign(params,state):
    assert state.keys()==params.keys()
    for k,p in params.items():p.copy_(state[k])
def batches(dev):
    i=2932
    for n in dev['sections']:
        if n:yield list(range(i,i+n))
        i+=n
    assert i==5739
    for i in range(0,2932,16):yield list(range(i,min(i+16,2932)))
@torch.no_grad()
def main():
    name=sys.argv[1]
    base,folder,cache=map(Path,sys.argv[2:5])
    bits=int(sys.argv[5])
    assert bits in (16,8)
    dest=here/name
    lock=load(dest/"lock.json")
    assert lock["script"]==sha(here/"fit.py")
    net=get_model(base,name)
    if bits==8:assert quantize(net)==150
    state=attach(net.model)
    net.cuda()
    gc.collect()
    torch.cuda.empty_cache()
    variants=[{k:torch.zeros_like(p) for k,p in state.items()}]+[validated(name,i,"cuda") for i in range(1,4)]
    dev=read_data(folder,name,'dev')
    scores=[[] for _ in variants]
    words=lock["words"]
    assert words==[dev["words"][0],dev["words"][len(dev["words"])//2]]
    start=time.monotonic()
    checks={}
    plan=list(batches(dev))
    assert len(plan)==513
    for i in [0,13,204,329,512]:
        ids,mask=batch_ids(dev,plan[i])
        assign(state,variants[2])
        checks[i]=net(input_ids=ids.cuda(),attention_mask=mask,use_cache=False,logits_to_keep=1).logits[:,-1,words].float()
    prefix,tail=split(net)
    for t,b in enumerate(plan):
        ids,mask=batch_ids(dev,b)
        z=prefix(input_ids=ids.cuda(),attention_mask=mask,use_cache=False).last_hidden_state
        for e,params in enumerate(variants):
            assign(state,params)
            h=tail(inputs_embeds=z,attention_mask=mask,use_cache=False).last_hidden_state
            out=net.lm_head(h[:,-1:])[:,-1,words].float()
            if t in checks and e==2:assert torch.equal(out,checks[t])
            scores[e].append(out[:,1]-out[:,0])
        if t%100==0:print(name,bits,t,round(time.monotonic()-start,1),flush=True)
    values=torch.stack([torch.cat(v) for v in scores])
    assert values.shape==(4,5739) and torch.isfinite(values).all()
    rec=dict(bits=bits,gpu=torch.cuda.get_device_name(),script=sha(Path(__file__)),lock=sha(dest/'lock.json'),
             data=sha(folder/'dev.json'),versions=[torch.__version__,transformers.__version__],batches=len(plan),
             direct_check=list(checks),seconds=time.monotonic()-start,scores=values.cpu().tolist(),
             epochs={e:sha(dest/f'e{e}.safetensors') for e in range(1,4)})
    save(dest/f'val-{bits}.json',rec)
    print('finished',round(rec['seconds'],1),flush=True)
if __name__=='__main__':main()
