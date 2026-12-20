"""2B diagnostic LoRA. Only the final token's last feed-forward sublayer is trainable."""
import os
os.environ.update(OMP_NUM_THREADS="4",HF_HUB_OFFLINE="1",HF_HUB_DISABLE_PROGRESS_BARS="1")
import json,hashlib,sys,time,math,platform
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from quant import Packed

base,work=map(Path,sys.argv[1:3])
dest=work/'pilot'
proj=('gate_proj','up_proj','down_proj')
words=[2083,2665,874,2233,9405,9175,9542,7179]
prefix='model.language_model.'
last=prefix+'layers.23.'
weights=base/'model.safetensors-00001-of-00001.safetensors'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def load(p):return json.loads(p.read_bytes())
def save(p,d):
    with p.open('x',encoding='utf8') as f:json.dump(d,f,indent=2,allow_nan=False)
def proof():
    reg=load(work/'train-input.json')
    assert sha(work/'train.json')==reg['sha256']=='cfd951d89b14c348e3723ab643c7292dce8ccff7d210fa239611726b0bf2ec9d'
    assert sha(weights)=='9d1a9edc371dd1dd1b067c1302c99122b70132cb1e7d7db029047508c8028a26'
    return dict(train=reg,versions=[torch.__version__,platform.python_version()],gpu=torch.cuda.get_device_name(),
        files={k:sha(work/k) for k in ('trial.py','quant.py','features.py','train-input.json','capture.py','measure.py')},
        recipe=dict(rank=16,alpha=16,dropout=0,modules=['model.layers.23.mlp.'+name for name in proj],
            loss='CE(plain no, plain yes)',lr=.0001,seed=0,optimizer='AdamW',weight_decay=0.,
            epochs=3,batch=16,precision='BF16 frozen, FP32 LoRA',selection='Diagnostic only. Apply B2 limits, no release.',
            evaluation='Each epoch with BF16, W8A16 and W4A16 base, separate LoRA. Single token primary.'))
class Linear(nn.Module):
    def __init__(self,w,bits):
        super().__init__()
        n,k=w.shape
        layer=nn.Linear(k,n,bias=False,device='meta',dtype=torch.bfloat16)
        layer.weight=nn.Parameter(w.cuda(),requires_grad=False)
        self.base=layer if bits==16 else Packed(layer,bits,'unpack' if bits==8 else 'native')
        self.A=nn.Parameter(torch.empty(16,k,device='cuda',dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
        self.B=nn.Parameter(torch.zeros(n,16,device='cuda',dtype=torch.float32))
    def forward(self,x):
        return self.base(x)+F.linear(F.linear(x.float(),self.A),self.B).to(x.dtype)
class Tail(nn.Module):
    def __init__(self,bits):
        super().__init__()
        with safe_open(str(weights),framework='pt',device='cpu') as f:
            self.norm1=f.get_tensor(last+'post_attention_layernorm.weight').cuda()
            self.norm2=f.get_tensor(prefix+'norm.weight').cuda()
            table=f.get_slice(prefix+'embed_tokens.weight')
            self.head=torch.stack([table[i:i+1,:][0] for i in words]).cuda()
            for k in proj:
                setattr(self,k,Linear(f.get_tensor(last+'mlp.'+k+'.weight'),bits))
        assert sum(p.numel() for p in self.parameters() if p.requires_grad)==393216
    def normal(self,x,w):
        v=x.float()
        return ((v*torch.rsqrt(v.square().mean(dim=-1,keepdim=True)+1e-6))*(1+w.float())).to(x.dtype)
    def forward(self,h):
        z=self.normal(h,self.norm1)
        v=h+self.down_proj(F.silu(self.gate_proj(z))*self.up_proj(z))
        return F.linear(self.normal(v,self.norm2),self.head).float()
    def adapter(self):
        return {'model.layers.23.mlp.'+name+'.lora_'+letter+'.weight':getattr(getattr(self,name),letter)
                for name in proj for letter in ('A','B')}
    def restore(self,path):
        state=load_file(str(path))
        assert self.adapter().keys()==state.keys()
        with torch.no_grad():
            for k,v in self.adapter().items():v.copy_(state[k])

def fit():
    lock=load(dest/'lock.json')
    assert proof()==lock
    torch.manual_seed(0)
    packet=load(work/'train.json')
    n=29265
    z=torch.empty(n,2048,dtype=torch.bfloat16)
    done=torch.zeros(n,dtype=torch.long)
    meta={}
    for gpu in ['4060','3080']:
        mat=work/('features-'+gpu+'.safetensors')
        q=load(mat.with_suffix('.json'))
        assert q['sha256']==sha(mat) and q['script']==sha(work/'features.py') and gpu in q['gpu']
        x=load_file(str(mat))
        assert x['residual'].dtype==z.dtype and len(x['ids'])==q['n']
        z[x['ids']]=x['residual']
        done.index_add_(0,x['ids'],torch.ones_like(x['ids']))
        meta[gpu]=q
    assert (done==1).all() and torch.isfinite(z).all()
    z=z.cuda()
    labels=torch.tensor(packet['y'],dtype=torch.long,device='cuda')
    assert labels.numel()==n and labels.sum().item()==3345
    model=Tail(16)
    trainable=list(model.adapter().values())
    opt=torch.optim.AdamW(trainable,lr=1e-4,weight_decay=0.)
    steps=[]
    start=time.time()
    for epoch,plan in enumerate(packet['plans'],1):
        assert len(plan)==1830 and sorted(k for b in plan for k in b)==list(range(n))
        running=torch.zeros((),device='cuda')
        for i,b in enumerate(plan):
            idx=torch.tensor(b,device='cuda')
            opt.zero_grad(set_to_none=True)
            logits=model(z[idx])[:,[0,4]]
            loss=F.cross_entropy(logits,labels[idx])
            loss.backward()
            opt.step()
            running+=loss.detach()*len(b)
        value=running.item()/n
        assert math.isfinite(value)
        path=dest/f'e{epoch}.safetensors'
        assert not path.exists()
        save_file({k:v.detach().cpu().contiguous() for k,v in model.adapter().items()},str(path))
        steps.append(dict(epoch=epoch,train_loss=value,sha256=sha(path),elapsed=time.time()-start))
        print(steps[-1],flush=True)
    save(dest/'fit.json',dict(lock=sha(dest/'lock.json'),shards=meta,steps=steps,parameters=393216))

@torch.inference_mode()
def replay():
    log=load(dest/'fit.json')
    assert sha(dest/'lock.json')==log['lock'] and load(dest/'lock.json')==proof()
    for bits in [16,8,4]:
        root=work/('bf16-repeat' if bits==16 else f'3080-{bits}')
        rep=load(root.with_suffix('.json'))
        assert rep['meta']['data']=='8156eaa04e9d068cd06cbb0891d55037bbdf57f48e99d5a90b8f125bc07e49de'
        assert rep['meta']['bits']==bits and rep['meta']['capture_sha']==sha(work/'capture.py')
        path=root.with_suffix('.safetensors')
        assert rep['meta']['residual_sha']==sha(path)
        z=load_file(str(path))['residual'].cuda()
        assert z.shape==(5739,2048)
        m=Tail(bits).eval()
        # Original order is nonempty queries then the 2,932 internal pairs.
        orig=torch.tensor([u for seq in rep['groups'].values() for u in seq]+rep['internal'])
        assert orig.shape==(5739,8)
        result=dict(sha=sha(root.with_suffix('.json')),lock=log['lock'],bits=bits,outputs=[])
        for e in range(4):
            if e:
                path=dest/f'e{e}.safetensors'
                assert sha(path)==log['steps'][e-1]['sha256']
                m.restore(path)
            pred=torch.cat([m(h) for h in z.split(128)]).cpu()
            assert pred.shape==orig.shape and torch.isfinite(pred).all()
            if e==0:
                raw=(pred-orig).abs()
                gap=lambda v:v[:,4]-v[:,0]
                g=(gap(pred)-gap(orig)).abs()
                result['drift']=dict(max=float(raw.max()),gap_max=float(g.max()),mean=float(g.mean()),
                    changed=int((g!=0).sum()),flips=int(((gap(pred)>=0)!=(gap(orig)>=0)).sum()))
                print(bits,result['drift'],flush=True)
            result['outputs'].append(pred.tolist())
        save(dest/f'outputs-{bits}.json',result)

if __name__=='__main__':
    if sys.argv[3]=='register':
        dest.mkdir()
        save(dest/'lock.json',proof())
        print('registered',sha(dest/'lock.json'))
    elif sys.argv[3]=='fit':fit()
    elif sys.argv[3]=='replay':replay()
    else:raise ValueError(sys.argv[3])
