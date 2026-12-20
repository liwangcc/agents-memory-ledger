"""Train all MLP blocks on the frozen B2 schedule. No prefix cache, no dev input."""
import sys, time, math
from pathlib import Path
here=Path(__file__).resolve().parent
support=here.parent/'recall-depth-20261215'
if not support.exists():support=here.parent/'ledger-full-1215'
sys.path.insert(0,str(support))
from prefix import get_model, read_data, sha, save, load, batch_ids, torch, transformers, WEIGHTS, TRAIN
from fit import Adapter
from safetensors.torch import save_file
import torch.nn.functional as F

plan=load(here/'plan.json')
for filename,digest in plan['support'].items():
    assert sha(support/filename)==digest, filename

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
    assert len(state)==144 and all(p.dtype==torch.float32 for p in state.values())
    assert {id(x) for x in model.parameters() if x.requires_grad}=={id(x) for x in state.values()}
    return state

def main():
    name,base,folder,cache=sys.argv[1:5]
    assert name in ('08','2b') and torch.cuda.is_bf16_supported()
    assert plan['gpu'][name] in torch.cuda.get_device_name()
    assert plan['train']==TRAIN
    print('Starting',name,torch.cuda.get_device_name(),torch.__version__,transformers.__version__)
    dest=here/name
    work=Path(cache).parents[1]/'paired-1215'/name
    work.mkdir(parents=True,exist_ok=True)
    resume=work/'resume.pt'
    if (dest/'e3.json').exists():
        raise RuntimeError('training already completed')
    data=read_data(Path(folder),name,'train')
    net=get_model(Path(base),name)
    words=plan['words']
    head=net.lm_head.weight[words].detach().cuda()
    emb=net.model.embed_tokens
    model=net.model
    model.embed_tokens=None
    model.cuda()
    state=attach(model)
    assert sum(x.numel() for x in state.values())=={'08':5308416,'2b':9437184}[name]
    assert head.dtype==torch.bfloat16 and not head.requires_grad
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False,'preserve_rng_state':False})
    model.train()
    assert model.config.attention_dropout==0 and model.is_gradient_checkpointing
    opt=torch.optim.AdamW(list(state.values()),lr=plan['lr'],weight_decay=0.,fused=True)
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
    torch.cuda.set_per_process_memory_fraction((5900 if name=='2b' else 3300)*2**20/torch.cuda.get_device_properties(0).total_memory)
    for micro in (16,):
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
            raise RuntimeError('full batch needs more memory, keep both schedules aligned')
    else:
        raise RuntimeError('no microbatch fits')
    info=dict(name=name,precision='BF16',optimizer='AdamW',weight_decay=0,script=sha(Path(__file__)),plan=sha(here/'plan.json'),weight=WEIGHTS[name],train=TRAIN,
              modules=list(state),parameters=sum(x.numel() for x in state.values()),words=words,
              seed=0,lr=plan['lr'],layers=24,rank=16,alpha=16,batch=16,micro=micro,epochs=3,
              torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
              probe_norms=norms,probe_loss=loss)
    start=time.monotonic()
    e0,s0,seen=1,0,0
    total=torch.zeros((),device='cuda')
    if resume.exists():
        ck=torch.load(resume,map_location='cpu',weights_only=True)
        lock=load(dest/'lock.json')
        assert ck['lock']==sha(dest/'lock.json')
        for k in ('script','plan','weight','train','modules','micro','torch','transformers','gpu'):assert lock[k]==info[k]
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
    for e,schedule in enumerate(data['plans'],1):
        if e<e0:continue
        for step,b in enumerate(schedule,1):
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
            if step in plan['save_steps']:
                tag=f'e{e}' if step==1830 else f'e{e-1}h'
                path=dest/f'{tag}.safetensors'
                scratch=path.with_suffix('.tmp')
                save_file({k:p.detach().cpu().contiguous() for k,p in state.items()},str(scratch))
                if path.exists():
                    from safetensors.torch import load_file
                    previous=load_file(str(path))
                    assert all(torch.equal(previous[k],v.cpu()) for k,v in state.items())
                    scratch.unlink()
                else:
                    scratch.replace(path)
                receipt=path.with_suffix('.json')
                if not receipt.exists():
                    save(receipt,dict(epoch=e if step==1830 else e-0.5,n=seen,steps=step,
                        loss=total.item()/seen,seconds=time.monotonic()-start,sha256=sha(path),
                        lock=sha(dest/'lock.json')))
                print('checkpoint',tag,sha(path))
            if step%200==0 or step in plan['save_steps']:
                tmp=resume.with_suffix('.tmp')
                torch.save(dict(epoch=e,step=step,seen=seen,total=total.item(),state=state,opt=opt.state_dict(),
                                elapsed=time.monotonic()-start,lock=sha(dest/'lock.json')),tmp)
                tmp.replace(resume)
        assert seen==29265 and math.isfinite(total.item())
        total.zero_()
        seen=0
    print('finished',name)

if __name__=='__main__':main()
