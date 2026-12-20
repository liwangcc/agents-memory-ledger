"""Train all MLP blocks on the frozen B2 schedule. No prefix cache, no dev input."""
import sys, time, math
from pathlib import Path
from prefix import get_model, read_data, sha, save, load, batch_ids, torch, transformers, WEIGHTS, TRAIN
from fit import Adapter
from safetensors.torch import save_file
import torch.nn.functional as F

here=Path(__file__).resolve().parent

def attach(model):
    torch.manual_seed(0)
    state={}
    assert len(model.layers)==24
    for i,layer in enumerate(model.layers):
        for name in ('gate_proj','up_proj','down_proj'):
            pair=Adapter(getattr(layer.mlp,name))
            setattr(layer.mlp,name,pair)
            for k in ('A','B'):
                state[f'model.layers.{i}.mlp.{name}.lora_{k}.weight']=getattr(pair,k)
    assert sum(x.numel() for x in state.values())==9437184
    assert {id(x) for x in model.parameters() if x.requires_grad}=={id(x) for x in state.values()}
    return state

def main():
    name,base,folder,cache=sys.argv[1:5]
    assert name=='2b'
    dest=here/name
    resume=Path(cache).parent.parent/'full-1215.pt'
    data=read_data(Path(folder),name,'train')
    net=get_model(Path(base),name)
    words=[2083,9405]
    head=net.lm_head.weight[words].detach().cuda()
    emb=net.model.embed_tokens
    model=net.model
    model.embed_tokens=None
    model.cuda()
    state=attach(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False,'preserve_rng_state':False})
    model.train()
    assert model.config.attention_dropout==0 and model.is_gradient_checkpointing
    opt=torch.optim.AdamW(list(state.values()),lr=.0001,weight_decay=0.,fused=True)
    def run(b,micro):
        opt.zero_grad(set_to_none=True)
        ids,mask=batch_ids(data,b)
        y=torch.tensor([data['y'][i] for i in b],device='cuda')
        loss=torch.zeros((),device='cuda')
        for i in range(0,len(b),micro):
            s=slice(i,i+micro)
            x=emb(ids[s]).cuda()
            h=model(inputs_embeds=x,attention_mask=mask[s],use_cache=False).last_hidden_state
            v=F.cross_entropy(F.linear(h[:,-1],head).float(),y[s],reduction='sum')/len(b)
            v.backward()
            loss+=v.detach()
        return loss

    def check():
        assert all(p.grad is not None for p in state.values())
        norms=torch.stack([p.grad.detach().norm() for p in state.values()])
        assert torch.isfinite(norms).all() and (norms[1::2]>0).all()
        return norms[1::2].tolist()

    probe=sorted(range(len(data['ids'])),key=lambda i:-len(data['ids'][i]))[:16]
    torch.cuda.set_per_process_memory_fraction(7350*2**20/torch.cuda.get_device_properties(0).total_memory)
    for micro in (16,8,4,2):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            loss=run(probe,micro).item()
            norms=check()
            assert math.isfinite(loss)
            print('probe',micro,loss,len(norms),'B grads',round(torch.cuda.max_memory_reserved()/2**20),'MiB')
            break
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            print('retry smaller batch',micro)
    else:
        raise RuntimeError('no microbatch fits')
    info=dict(script=sha(Path(__file__)),plan=sha(here/'plan.json'),weight=WEIGHTS[name],train=TRAIN,
              modules=list(state),parameters=sum(x.numel() for x in state.values()),words=words,
              seed=0,lr=.0001,layers=24,rank=16,alpha=16,batch=16,micro=micro,epochs=3,
              torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
              probe_norms=norms,probe_loss=loss)
    start=time.monotonic()
    e0,s0,seen=1,0,0
    total=torch.zeros((),device='cuda')
    if resume.exists():
        ck=torch.load(resume,map_location='cpu',weights_only=True)
        lock=load(dest/'lock.json')
        assert ck['lock']==sha(dest/'lock.json')
        for k in ('script','plan','weight','train','modules','micro'):assert lock[k]==info[k]
        opt.load_state_dict(ck['opt'])
        with torch.no_grad():
            for k,p in state.items():p.copy_(ck['state'][k])
        e0,s0,seen=ck['epoch'],ck['step'],ck['seen']
        total.fill_(ck['total'])
        start-=ck['elapsed']
        print('resumed',e0,s0)
    else:
        dest.mkdir(exist_ok=False)
        save(dest/'lock.json',info)
    for e,plan in enumerate(data['plans'],1):
        if e<e0:continue
        for step,b in enumerate(plan,1):
            if e==e0 and step<=s0:continue
            loss=run(b,micro)
            if step==1:check()
            opt.step()
            total+=loss*len(b)
            seen+=len(b)
            if step%50==0 or step in (1,10,1830):
                avg=total.item()/seen
                assert math.isfinite(avg)
                print('epoch',e,step,round(avg,6),round(time.monotonic()-start,1),'s',
                      round(torch.cuda.max_memory_reserved()/2**20),'MiB')
            if step%200==0 or step==1830:
                tmp=resume.with_suffix('.tmp')
                torch.save(dict(epoch=e,step=step,seen=seen,total=total.item(),state=state,opt=opt.state_dict(),
                                elapsed=time.monotonic()-start,lock=sha(dest/'lock.json')),tmp)
                tmp.replace(resume)
        assert seen==29265 and math.isfinite(total.item())
        path=dest/f'e{e}.safetensors'
        if not path.exists():
            save_file({k:p.detach().cpu().contiguous() for k,p in state.items()},str(path))
        if not (dest/f'e{e}.json').exists():
            save(dest/f'e{e}.json',dict(epoch=e,n=seen,steps=len(plan),loss=total.item()/seen,
                 seconds=time.monotonic()-start,sha256=sha(path),lock=sha(dest/'lock.json')))
        total.zero_()
        seen=0
    print('finished')

if __name__=='__main__':main()
