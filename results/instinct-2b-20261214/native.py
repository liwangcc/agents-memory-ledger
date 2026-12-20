"""Time the same Windows queries including tokenization, adapter and CPU readback."""
import os
os.environ.update(OMP_NUM_THREADS='4',HF_HUB_OFFLINE='1',HF_HUB_DISABLE_PROGRESS_BARS='1',TOKENIZERS_PARALLELISM='false')
import json,time,gc,sys,platform
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'instinct-dev-20261214'))
from score import inp,t,judge,check_model,file_sha
from transformers import AutoModelForCausalLM,AutoTokenizer
from safetensors.torch import load_file
import torch,numpy as np,transformers
from torch.nn import functional as F
from quant import Packed

def get_model(bits):
    if not bits:
        check_model(inp.base,'live')
        ans=t.lora.Answers(inp.base,"v4")
        return judge.legacy_adapter(t.lora.load_base(inp.base),inp.live),ans.tokenizer,ans.ids
    base=Path(sys.argv[1])
    assert file_sha(base/'model.safetensors-00001-of-00001.safetensors')=='9d1a9edc371dd1dd1b067c1302c99122b70132cb1e7d7db029047508c8028a26'
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False,padding_side='left')
    net,info=AutoModelForCausalLM.from_pretrained(base,dtype=torch.bfloat16,device_map={'':'cpu'},
        output_loading_info=True,use_safetensors=True,local_files_only=True,trust_remote_code=False,use_kernels=False)
    assert not any(info.get(k) for k in ('missing_keys','mismatched_keys','error_msgs'))
    layers=[(k,m) for k,m in net.named_modules() if isinstance(m,torch.nn.Linear) and k.startswith('model.layers.') and m.out_features>=128]
    assert len(layers)==150
    with torch.no_grad():
        for k,m in layers:
            net.set_submodule(k,Packed(m.cuda(),bits,'unpack' if bits==8 else 'native'))
            m.cpu()
    net=net.cuda()
    p=out/'pilot/e2.safetensors'
    assert file_sha(p)==inp.load(out/'pilot/fit.json')['steps'][1]['sha256']
    weights=load_file(str(p),device='cuda')
    def adapter(prefix):
        def add(module,args,value):
            temp=F.linear(args[0].float(),weights[prefix+'.lora_A.weight'])
            return value+F.linear(temp,weights[prefix+'.lora_B.weight']).to(value.dtype)
        return add
    for proj in ('gate','up','down'):
        prefix='model.layers.23.mlp.'+proj+'_proj'
        net.get_submodule(prefix).register_forward_hook(adapter(prefix))
    return net,tok,[2083,9405]

def run(bits):
    dest=out/('native-'+(str(bits) if bits else 'live')+'.json')
    assert not dest.exists()
    t.set_seed(0)
    net,tok,words=get_model(bits)
    net.eval()
    assert [tok.encode(w,add_special_tokens=False) for w in ('no','yes')]==[[i] for i in words]
    @torch.inference_mode()
    def call(seq):
        batch=tok(seq,padding=True,add_special_tokens=False,return_tensors="pt").to(net.device)
        logits=net(**batch,use_cache=False,logits_to_keep=1).logits[:,-1].float()
        return logits[:,words].cpu().numpy()
    for seq in [seq for _,keys,seq in inp.bundles if keys][:6]:call(seq)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    groups={}
    ms={}
    for i,(_,keys,seq) in enumerate(inp.bundles):
        if i<65 or 258<=i<283:
            if seq:
                ts=time.perf_counter()
                pred=call(seq)
                ms[i]=(time.perf_counter()-ts)*1000
                assert pred.shape==(len(keys),2) and np.isfinite(pred).all()
                groups[i]=pred.tolist()
            else:groups[i]=[]
    meta=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,transformers=transformers.__version__,
        system=platform.system(),text=inp.text_sha,script=file_sha(Path(__file__)),kernel=file_sha(out/'quant.py'),
        adapter=file_sha(out/'pilot/e2.safetensors') if bits else check_model(inp.base,'live')['adapter'],
        peak_mib=torch.cuda.max_memory_allocated()/2**20,bits=bits)
    with dest.open('x',encoding='utf8') as f:json.dump(dict(meta=meta,ms=ms,groups=groups),f,allow_nan=False)
    print(bits,meta['peak_mib'],np.percentile([v for k,v in ms.items() if k<258],[50,95]),flush=True)
for n in sys.argv[2:]:
    run(int(n))
    gc.collect()
    torch.cuda.empty_cache()
