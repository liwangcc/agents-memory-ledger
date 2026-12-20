"""Full decoder with epoch 2 attached. Also branch at the last MLP to check epochs 0, 1, 3."""
import os
os.environ.update(OMP_NUM_THREADS="4",HF_HUB_OFFLINE="1",HF_HUB_DISABLE_PROGRESS_BARS="1")
import json,hashlib,sys,time,gc
from pathlib import Path
import torch,transformers
from torch.nn import functional as F
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM
from quant import Packed,check

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

script=Path(__file__).resolve()
base,data,pilot,dest=map(Path,sys.argv[1:5])
bits=int(sys.argv[5])
assert bits==16 and not dest.exists()
def load(p):return json.loads(p.read_bytes())
reg=load(pilot/"fit.json")
assert reg["lock"]==sha(pilot/"lock.json")==sys.argv[6]
assert sha(script.with_name('quant.py'))==load(pilot/"lock.json")["files"]["quant.py"]
assert sha(data)=="8156eaa04e9d068cd06cbb0891d55037bbdf57f48e99d5a90b8f125bc07e49de"
assert sha(base/"model.safetensors-00001-of-00001.safetensors")=="3ea8b474c562e9786835eb63e442401f5d5ebe28ad173c656c07703a88438bf2"
assert sha(script)==load(pilot/"lock.json")["files"]["validate.py"]
packet=load(data)
assert packet['words']==[2083,2665,874,2233,9405,9175,9542,7179]
start=time.perf_counter()
def log(*a):print(bits,round(time.perf_counter()-start,1),*a,flush=True)
gpu=torch.cuda.get_device_name()
backend="unpack" if bits==8 else "native" if bits==4 else "bf16"
if bits<16:check(bits,backend)
torch.manual_seed(0)
net,info=AutoModelForCausalLM.from_pretrained(base,dtype=torch.bfloat16,device_map={'':'cpu'},
    output_loading_info=True,use_safetensors=True,local_files_only=True,trust_remote_code=False,use_kernels=False)
assert not any(info.get(k) for k in ('missing_keys','mismatched_keys','error_msgs'))
assert net.lm_head.weight is net.model.embed_tokens.weight
if bits!=16:
    layers=[(k,m) for k,m in net.named_modules() if isinstance(m,torch.nn.Linear) and k.startswith('model.layers.') and m.out_features>=128]
    assert len(layers)==150
    with torch.no_grad():
        for k,m in layers:
            net.set_submodule(k,Packed(m.cuda(),bits,backend))
            m.cpu()
    del layers,m
gc.collect()
torch.cuda.empty_cache()
net=net.cuda().eval()
states=[None]
for e,step in enumerate(reg['steps'],1):
    path=pilot/f'e{e}.safetensors'
    assert sha(path)==step['sha256']
    st=load_file(str(path),device='cuda')
    assert len(st)==6
    states.append(st)

last=net.model.layers[23]
h=[]
def tap(module,args):
    h.append(args[0])
hook=last.post_attention_layernorm.register_forward_pre_hook(tap)
def adapt(prefix):
    def add(module,args,value):
        if arm:
            w=states[arm]
            ax=F.linear(args[0].float(),w[prefix+'.lora_A.weight'])
            return value+F.linear(ax,w[prefix+'.lora_B.weight']).to(value.dtype)
    return add
for name in ('gate_proj','up_proj','down_proj'):
    path='model.layers.23.mlp.'+name
    net.get_submodule(path).register_forward_hook(adapt(path))
ids=packet['ids']
i=2932
batches=[]
for n in packet['sections']:
    if n:batches.append(ids[i:i+n])
    i+=n
assert i==len(ids)==5739
batches.extend(ids[i:min(i+16,2932)] for i in range(0,2932,16))
log(gpu,'batches',len(batches))
labels=packet['words']
scores=[[] for _ in range(4)]
with torch.inference_mode():
    for t,rows in enumerate(batches):
        width=max(map(len,rows))
        x=torch.tensor([[packet['pad']]*(width-len(s))+s for s in rows],device='cuda')
        mask=torch.tensor([[0]*(width-len(s))+[1]*len(s) for s in rows],device='cuda')
        h.clear()
        arm=2
        full=net(input_ids=x,attention_mask=mask,use_cache=False,logits_to_keep=1).logits[:,-1,labels].float()
        scores[2].append(full.cpu())
        assert len(h)==1
        residual=h[0]
        for arm in (0,1,3,2):
            normed=last.post_attention_layernorm(residual)
            updated=residual+last.mlp(normed)
            pred=net.lm_head(net.model.norm(updated)[:,-1:,:])[:,-1,labels].float()
            if arm==2:
                assert torch.equal(full,pred),float((full-pred).abs().max())
            else:scores[arm].append(pred.cpu())
        del residual,normed,updated
        if t%100==0:log('batch',t)
for i,blocks in enumerate(scores):
    v=torch.cat(blocks)
    assert v.shape==(5739,8) and torch.isfinite(v).all()
    scores[i]=v.tolist()
result=dict(bits=bits,gpu=gpu,backend=backend,script=sha(script),lock=reg["lock"],fit=sha(pilot/"fit.json"),
    data=sha(data),versions=[torch.__version__,transformers.__version__],batches=len(batches),
    direct_epoch=2,peak_mib=torch.cuda.max_memory_allocated()/2**20,seconds=time.perf_counter()-start,outputs=scores)
with dest.open("x",encoding="utf8") as f:json.dump(result,f,separators=(',',':'),allow_nan=False)
log('done',sha(dest))
