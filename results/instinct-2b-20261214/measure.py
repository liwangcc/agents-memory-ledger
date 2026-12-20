"""Run the same 5,739 token sequences offline. Write logits only, never input text."""
import argparse,os,sys,time,gc,json,hashlib,platform
from pathlib import Path
os.environ.update(OMP_NUM_THREADS="4",HF_HUB_OFFLINE="1",HF_HUB_DISABLE_PROGRESS_BARS="1",TOKENIZERS_PARALLELISM="false")
import numpy as np
import torch
import transformers
from quant import Packed,check
from transformers import AutoModelForCausalLM

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

p=argparse.ArgumentParser()
p.add_argument('model',type=Path)
p.add_argument('data',type=Path)
p.add_argument('dest',type=Path)
p.add_argument('bits',type=int,choices=(4,8,16))
p.add_argument('--quick',action='store_true')
args=p.parse_args()
start=time.perf_counter()
def info(*msg):print(round(time.perf_counter()-start,2),*msg,flush=True)
assert not args.dest.exists()
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
meta=dict(bits=args.bits,gpu=torch.cuda.get_device_name(),os=platform.system(),torch=torch.__version__,
          transformers=transformers.__version__,python=platform.python_version(),quick=args.quick,
          script=sha(Path(__file__)),kernel=sha(Path(__file__).with_name('quant.py')),data=sha(args.data),
          revision='37e8252adbae8b5c3cf41d8195a031f5d2da0398')
assert meta['data']=='8156eaa04e9d068cd06cbb0891d55037bbdf57f48e99d5a90b8f125bc07e49de'
assert sha(args.model/'config.json')=='ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4'
assert sha(args.model/'model.safetensors.index.json')=='439548d585a6f865a04763f04b369ab312836461bc2592071d466219a4c6addd'
data=json.loads(args.data.read_bytes())
assert len(data['ids'])==5739 and len(data['sections'])==346
info(meta)
meta['weight']=sha(args.model/'model.safetensors-00001-of-00001.safetensors')
assert meta['weight']=='9d1a9edc371dd1dd1b067c1302c99122b70132cb1e7d7db029047508c8028a26'
if args.bits!=16:
    meta['kernel_check']=check(args.bits)
info('weight verified')
torch.manual_seed(0)
net,loaded=AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,device_map={'':'cpu'},
    output_loading_info=True,use_safetensors=True,local_files_only=True,trust_remote_code=False,use_kernels=False)
assert not any(loaded.get(k) for k in ('missing_keys','mismatched_keys','error_msgs')),str(loaded)[:1000]
assert net.lm_head.weight is net.model.embed_tokens.weight
meta['model']=type(net).__name__
meta['parameter_count']=sum(p.numel() for p in net.parameters())
meta['embedding_count']=net.lm_head.weight.numel()
layers=[(k,m) for k,m in net.named_modules() if isinstance(m,torch.nn.Linear) and k.startswith('model.layers.') and m.out_features>=128]
assert len(layers)==150,len(layers)
meta['eligible']=sum(m.weight.numel() for k,m in layers)
meta['projections']=len(layers) if args.bits<16 else 0
info('text model',meta['parameter_count'],'eligible',meta['eligible'])
if args.bits<16:
    with torch.no_grad():
        for k,m in layers:
            net.set_submodule(k,Packed(m.cuda(),args.bits))
            m.cpu()
        del m
del layers
gc.collect()
torch.cuda.empty_cache()
net=net.cuda().eval()
assert net.lm_head.weight is net.model.embed_tokens.weight
assert all(t.is_cuda for t in net.parameters())
meta['bytes']=sum(t.numel()*t.element_size() for t in list(net.parameters())+list(net.buffers()))
meta['startup_peak_mib']=torch.cuda.max_memory_allocated()/2**20
info('resident MiB',meta['bytes']/2**20,'free MiB',torch.cuda.mem_get_info()[0]/2**20)
labels=data['words']
@torch.inference_mode()
def forward(seq):
    width=max(map(len,seq))
    ids=[[data['pad']]*(width-len(s))+s for s in seq]
    mask=[[0]*(width-len(s))+[1]*len(s) for s in seq]
    y=net(input_ids=torch.tensor(ids,device='cuda'),attention_mask=torch.tensor(mask,device='cuda'),
          use_cache=False,logits_to_keep=1).logits[:,-1,labels].float().cpu()
    assert y.shape==(len(seq),8) and bool(torch.isfinite(y).all())
    return y.tolist()

batches=[]
pos=2932
for size in data['sections']:
    batches.append(data['ids'][pos:pos+size])
    pos+=size
assert pos==5739
for seq in [b for b in batches if b][:6]:forward(seq)
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
info('warmed')
logits={}
times={}
for idx,seq in enumerate(batches):
    if args.quick and not (idx<65 or 258<=idx<283):continue
    if seq:
        t=time.perf_counter()
        logits[idx]=forward(seq)
        times[idx]=(time.perf_counter()-t)*1000
    else:logits[idx]=[]
    if idx%50==0:info('query',idx, 'median ms',round(float(np.median(list(times.values()))),1))
meta['query_peak_mib']=torch.cuda.max_memory_allocated()/2**20
inside=[]
if not args.quick:
    for i in range(0,2932,16):
        inside.extend(forward(data['ids'][i:min(i+16,2932)]))
        if i%640==0:info('internal',i)
meta['peak_mib']=torch.cuda.max_memory_allocated()/2**20
meta['elapsed']=time.perf_counter()-start
with args.dest.open('x',encoding='utf8') as f:
    json.dump(dict(meta=meta,internal=inside,groups=logits,ms=times),f,separators=(',',':'),allow_nan=False)
info('finished',args.dest,sha(args.dest),meta['peak_mib'])
