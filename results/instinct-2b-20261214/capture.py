"""Same inference as measure.py, also retain input to the last MLP locally for LoRA replay."""
import os
os.environ.update(OMP_NUM_THREADS="4",HF_HUB_OFFLINE="1",HF_HUB_DISABLE_PROGRESS_BARS="1")
import runpy,sys,json,hashlib
from pathlib import Path
from unittest.mock import patch
import quant,torch
from transformers import AutoModelForCausalLM
from safetensors.torch import save_file

root=Path(__file__).resolve().parent
dest=Path(sys.argv[3])
bits=int(sys.argv[4])
assert bits in (4,8,16)
features=[]
orig=AutoModelForCausalLM.from_pretrained
normal=quant.check
def tapped(*args,**kwargs):
    model,info=orig(*args,**kwargs)
    def hook(module,inputs):
        features.append(inputs[0][:,-1].detach().cpu().contiguous())
    model.model.layers[-1].post_attention_layernorm.register_forward_pre_hook(hook)
    return model,info

class WeightOnly(quant.Packed):
    def __init__(self,layer,bits,backend='native'):
        super().__init__(layer,bits,'unpack' if bits==8 else 'native')

with patch.object(AutoModelForCausalLM,'from_pretrained',tapped),patch.object(quant,'Packed',WeightOnly):
    with patch.object(quant,'check',lambda bits:normal(bits,'unpack' if bits==8 else 'native')):
        runpy.run_path(str(root/'measure.py'),run_name='__main__')
rec=json.loads(dest.read_bytes())
rec['meta'].update(capture_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   backend={4:'native',8:'unpack',16:'bf16'}[bits])
if '--quick' not in sys.argv:
    mat=torch.cat(features[6:])
    assert mat.shape==(5739,2048)
    path=dest.with_suffix('.safetensors')
    save_file({'residual':mat},str(path))
    rec['meta']['residual_sha']=hashlib.sha256(path.read_bytes()).hexdigest()
dest.write_text(json.dumps(rec,separators=(',',':'),allow_nan=False),encoding='utf8')
print('sealed',hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
