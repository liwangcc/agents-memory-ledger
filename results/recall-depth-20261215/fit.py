"""Equal coverage for Qwen3 0.6B and Instinct 0.8B/2B. Use private, row-indexed BF16 caches."""
from prefix import WEIGHTS, get_model, read_data, sha, save, load, batch_ids
import math,sys,time,copy,gc
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file,save_file

class Adapter(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.A=nn.Parameter(torch.empty(16,base.in_features,device='cuda',dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
        self.B=nn.Parameter(torch.zeros(base.out_features,16,device='cuda',dtype=torch.float32))
    def forward(self,x):
        return self.base(x)+F.linear(F.linear(x,self.A.to(x.dtype)),self.B.to(x.dtype))

def attach(model):
    torch.manual_seed(0)
    state={}
    for i in range(len(model.layers)-4,len(model.layers)):
        mlp=model.layers[i].mlp
        for name in ('gate_proj','up_proj','down_proj'):
            layer=Adapter(getattr(mlp,name))
            setattr(mlp,name,layer)
            for letter in ('A','B'):
                state[f'model.layers.{i}.mlp.{name}.lora_{letter}.weight']=getattr(layer,letter)
    assert len(state)==24 and {id(p) for p in state.values()}=={id(p) for p in model.parameters() if p.requires_grad}
    return state

def split(net):
    model=net.model
    tail=copy.copy(model)
    tail._modules=model._modules.copy()
    tail.layers=model.layers[-4:]
    tail.embed_tokens=None
    if hasattr(model.config,"layer_types"):
        assert model.config.layer_types[:4]==model.config.layer_types[-4:]
    model.layers=model.layers[:-4]
    model.norm=nn.Identity()
    return model,tail

def spans(cache,packet,receipt):
    lookup={}
    for entry in receipt["shards"]:
        path=cache/entry["name"]
        assert sha(path)==entry["sha"]
        part=load_file(str(path))
        for i,row in zip(part['rows'].tolist(),part["hidden"],strict=True):
            assert i not in lookup and row.size(0)>=len(packet["ids"][i])
            lookup[i]=row[-len(packet["ids"][i]):]
    assert set(lookup)==set(range(29265))
    return lookup

def main():
    name=sys.argv[1]
    base,folder,cache=map(Path,sys.argv[2:5])
    dest=Path(__file__).resolve().parent/name
    receipt=load(cache/"complete.json")
    assert receipt["source"]==sha(Path(__file__).with_name('prefix.py'))
    assert receipt["weight"]==WEIGHTS[name] and receipt["train"]==sha(folder/'train.json')
    train=read_data(folder,name,'train')
    net=get_model(base,name)
    words=[2152,9693] if name=='06' else [2083,9405]
    head=net.lm_head.weight[words].detach().cuda()
    emb=net.model.embed_tokens
    net.model.embed_tokens=None
    state=attach(net.model)
    prefix,tail=split(net)
    tail.cuda()
    assert all(v.is_cuda for v in state.values())
    opt=torch.optim.AdamW(list(state.values()),lr=.0001,weight_decay=0.,fused=True)
    desc=dict(name=name,prefix={k:v for k,v in receipt.items() if k!='shards'},train=sha(folder/'train.json'),
              script=sha(Path(__file__)),cache=sha(cache/"complete.json"),
              rank=16,alpha=16,batch=16,lr=.0001,words=words,epochs=3,seed=0,loss="CE(no,yes)",
              layers=4,parameters=sum(p.numel() for p in state.values()),modules=list(state))
    print("verifying shards",name,desc['parameters'],flush=True)
    lookup=spans(cache,train,receipt)
    def padded(batch):
        lengths=[len(train['ids'][i]) for i in batch]
        width=max(lengths)
        x=torch.zeros(len(batch),width,head.shape[1],dtype=head.dtype)
        mask=torch.zeros(len(batch),width,dtype=torch.int64)
        for j,i in enumerate(batch):
            x[j,-lengths[j]:].copy_(lookup[i])
            mask[j,-lengths[j]:]=1
        return x.cuda(non_blocking=True),mask.cuda(non_blocking=True)
    def run(x,mask):
        h=tail(inputs_embeds=x,attention_mask=mask,use_cache=False).last_hidden_state
        return F.linear(h[:,-1],head).float()
    # Rebatching with left padding may change BF16 rounding. Quantify that drift on fixed batch indices.
    with torch.no_grad():
        prefix.cuda()
        gaps=[]
        for i in [0,37,641,1500,1829]:
            b=train['plans'][0][i]
            ids,mask=batch_ids(train,b)
            ref=run(prefix(inputs_embeds=emb(ids).cuda(),attention_mask=mask,use_cache=False).last_hidden_state,mask)
            pred=run(*padded(b))
            gaps.extend((ref.diff(dim=-1)-pred.diff(dim=-1)).abs().view(-1).tolist())
        desc["cache_check"]=dict(n=len(gaps),mean=sum(gaps)/len(gaps),max=max(gaps))
        print("cache vs direct",desc['cache_check'],flush=True)
        assert desc['cache_check']['mean']<.5 and max(gaps)<4
    del net,emb,prefix
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    dest.mkdir(exist_ok=False)
    save(dest/'lock.json',desc)
    start=time.monotonic()
    for epoch,plan in enumerate(train['plans'],1):
        total=torch.zeros((),device='cuda')
        seen=0
        for step,b in enumerate(plan,1):
            x,mask=padded(b)
            y=torch.tensor([train['y'][i] for i in b],device='cuda')
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(run(x,mask),y)
            loss.backward()
            if step==1:
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in state.values())
                assert all(p.grad.abs().max()>0 for k,p in state.items() if 'lora_B' in k)
            opt.step()
            total+=loss.detach()*len(b)
            seen+=len(b)
            if step%100==0 or step in (1,10,1830):
                v=total.item()/seen
                assert math.isfinite(v)
                print(name,epoch,step,round(v,6),round(time.monotonic()-start,1),"s",round(torch.cuda.max_memory_allocated()/2**20),"MiB",flush=True)
        path=dest/f'e{epoch}.safetensors'
        save_file({k:p.detach().cpu().contiguous() for k,p in state.items()},str(path))
        save(dest/f'e{epoch}.json',dict(epoch=epoch,n=seen,steps=len(plan),loss=v,seconds=time.monotonic()-start,
                                        sha256=sha(path),lock=sha(dest/'lock.json')))
if __name__=='__main__':main()
