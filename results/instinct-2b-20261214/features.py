"""Precompute fixed BF16 inputs to layer 23's MLP for training. No development rows."""
import os
os.environ.update(OMP_NUM_THREADS="4",HF_HUB_OFFLINE="1",HF_HUB_DISABLE_PROGRESS_BARS="1")
import torch,sys,time,hashlib,json,transformers
from transformers import AutoModelForCausalLM
from safetensors.torch import save_file
from pathlib import Path

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

base,work=map(Path,sys.argv[1:3])
gpu=sys.argv[3]
assert gpu in ('3080','4060') and gpu in torch.cuda.get_device_name()
target=work/f'features-{gpu}.safetensors'
assert not target.exists()
start=time.monotonic()
info=lambda *m:print(round(time.monotonic()-start,2),*m,flush=True)
assert sha(work/'train.json')=='cfd951d89b14c348e3723ab643c7292dce8ccff7d210fa239611726b0bf2ec9d'
assert sha(base/'model.safetensors-00001-of-00001.safetensors')=='9d1a9edc371dd1dd1b067c1302c99122b70132cb1e7d7db029047508c8028a26'
packet=json.loads((work/'train.json').read_bytes())
data=packet['ids']
order=sorted(range(len(data)),key=lambda i:(len(data[i]),i))
assert len(order)==29265
# Interleaved whole 16-row batches keep the length distributions close.
batches=[order[j:j+16] for j in range(0,len(order),16) if (j//16)%2==int(gpu=='3080')]
net,meta=AutoModelForCausalLM.from_pretrained(base,dtype=torch.bfloat16,device_map={'':'cpu'},
    output_loading_info=True,use_safetensors=True,local_files_only=True,trust_remote_code=False,use_kernels=False)
assert not any(meta.get(k) for k in ('missing_keys','mismatched_keys','error_msgs'))
# Embed on CPU, pass embeddings to the decoder. Do not need the large vocabulary projection.
emb=net.model.embed_tokens
net.model.embed_tokens=None
net.lm_head=None
net=net.cuda().eval()
hidden=[]
def capture(module,inputs):
    hidden.append(inputs[0][:,-1].detach().clone())
net.model.layers[-1].post_attention_layernorm.register_forward_pre_hook(capture)
info('loaded',gpu,len(batches))
allids=[]
with torch.inference_mode():
    for idx,batch in enumerate(batches,1):
        rows=[data[i] for i in batch]
        w=max(map(len,rows))
        ids=torch.tensor([[packet['pad']]*(w-len(r))+r for r in rows])
        mask=torch.tensor([[0]*(w-len(r))+[1]*len(r) for r in rows],device='cuda')
        net.model(inputs_embeds=emb(ids).cuda(),attention_mask=mask,use_cache=False)
        allids.extend(batch)
        if idx%100==0 or idx in (1,10,len(batches)):
            torch.cuda.synchronize()
            info('batch',idx,'/',len(batches),len(allids),round(torch.cuda.max_memory_allocated()/2**20))
    feats=torch.cat(hidden).cpu()
assert feats.shape==(len(allids),2048) and torch.isfinite(feats).all()
save_file({'ids':torch.tensor(allids),'residual':feats},str(target))
proof=dict(script=sha(Path(__file__)),gpu=torch.cuda.get_device_name(),n=len(allids),sha256=sha(target),
    versions=[torch.__version__,transformers.__version__],seconds=time.monotonic()-start)
target.with_suffix('.json').write_text(json.dumps(proof,indent=2),encoding='utf8')
info(proof)
