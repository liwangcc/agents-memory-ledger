"""Precompute the frozen prefix once per checkpoint family. Private cache stays outside the repo."""
import os
os.environ.update(OMP_NUM_THREADS="4",HF_HUB_OFFLINE="1",HF_HUB_DISABLE_PROGRESS_BARS="1",TOKENIZERS_PARALLELISM="false")
import hashlib,json,time,sys
from pathlib import Path
import torch, transformers
from torch import nn
from transformers import AutoModelForCausalLM
from safetensors.torch import save_file

WEIGHTS={
    "2b":"9d1a9edc371dd1dd1b067c1302c99122b70132cb1e7d7db029047508c8028a26",
    "08":"3ea8b474c562e9786835eb63e442401f5d5ebe28ad173c656c07703a88438bf2",
    "06":"27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b"}
TRAIN="cfd951d89b14c348e3723ab643c7292dce8ccff7d210fa239611726b0bf2ec9d"
DEV="8156eaa04e9d068cd06cbb0891d55037bbdf57f48e99d5a90b8f125bc07e49de"
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,obj):
    with path.open("x",encoding="utf8") as f:json.dump(obj,f,indent=2,allow_nan=False)
def load(p):return json.loads(p.read_bytes())
def read_data(folder,model,split):
    path=folder/(split+".json")
    digest=sha(path)
    if model=="06":
        assert digest==load(folder/"origin.json")[split]
    else:
        assert digest==dict(train=TRAIN,dev=DEV)[split]
    packet=load(path)
    if split=="train":
        assert len(packet['ids'])==len(packet['y'])==29265 and sum(packet['y'])==3345
        assert len(packet['plans'])==3
        for p in packet['plans']:
            assert len(p)==1830 and sorted(i for b in p for i in b)==list(range(29265))
    else:
        assert len(packet['ids'])==5739 and sum(packet['sections'])==2807 and len(packet['sections'])==346
    return packet
def get_model(base,name):
    assert sha(next(base.glob("*.safetensors")))==WEIGHTS[name]
    net,meta=AutoModelForCausalLM.from_pretrained(base,dtype=torch.bfloat16,device_map={'':'cpu'},
        output_loading_info=True,use_safetensors=True,local_files_only=True,trust_remote_code=False,use_kernels=False)
    assert not any(meta.get(k) for k in ('missing_keys','mismatched_keys','error_msgs'))
    assert net.lm_head.weight is net.model.embed_tokens.weight
    assert len(net.model.layers)==(28 if name=="06" else 24)
    return net.requires_grad_(False).eval()
def batch_ids(packet,b):
    rows=[packet['ids'][i] for i in b]
    w=max(map(len,rows))
    ids=torch.tensor([[packet['pad']]*(w-len(r))+r for r in rows])
    mask=torch.tensor([[0]*(w-len(r))+[1]*len(r) for r in rows],device='cuda')
    return ids,mask
def main():
    name=sys.argv[1]
    base,folder,cache=map(Path,sys.argv[2:5])
    cache.mkdir(exist_ok=True,parents=True)
    assert not (cache/"complete.json").exists()
    train=read_data(folder,name,"train")
    start=time.perf_counter()
    net=get_model(base,name)
    model=net.model
    emb=model.embed_tokens
    model.embed_tokens=None
    model.layers=model.layers[:-4]
    model.norm=nn.Identity()
    model.cuda()
    desc=dict(name=name,source=sha(Path(__file__)),train=sha(folder/'train.json'),weight=WEIGHTS[name],
              gpu=torch.cuda.get_device_name(),torch=torch.__version__,transformers=transformers.__version__,
              depth=len(model.layers),shards=[])
    print("prefix",desc,flush=True)
    order=sorted(range(29265),key=lambda i:len(train['ids'][i]))
    with torch.no_grad():
        for step,j in enumerate(range(0,len(order),32)):
            b=order[j:j+32]
            target=cache/f"{step:04}.safetensors"
            ids,mask=batch_ids(train,b)
            z=model(inputs_embeds=emb(ids).cuda(),attention_mask=mask,use_cache=False).last_hidden_state
            z=z.cpu().contiguous()
            assert torch.isfinite(z).all()
            save_file({"rows":torch.tensor(b),"hidden":z},str(target))
            desc["shards"].append(dict(name=target.name,sha=sha(target)))
            if step%50==0 or step==914:
                print(step+1, "of 915",round(time.perf_counter()-start,2),"seconds",
                      round(torch.cuda.max_memory_allocated()/2**20),"MiB",flush=True)
    desc['seconds']=time.perf_counter()-start
    save(cache/"complete.json",desc)
if __name__=="__main__":main()
