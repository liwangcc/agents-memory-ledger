import hashlib,json,sys,platform
from pathlib import Path
import importlib.metadata as im
home=Path(__file__).resolve().parent
base=Path('/mnt/d/aiproject/agents-memory-ledger-models')
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def check():
    pkg=read(home/'package.json')
    assert all(sha(home/name)==v for name,v in pkg['files'].items())
    absent=[]
    for name,v in pkg['models'].items():
        if not (base/name).is_file():
            absent.append(name)
            continue
        assert sha(base/name)==v,name
    print('missing',absent)
    # The judge is loaded with AutoModelForCausalLM. No SentenceTransformer wrapper is used for it.
    assert set(absent)<={'qwen3-base/modules.json','qwen3-base/sentence_bert_config.json',
                         'qwen3-base/1_LogitScore/config.json','qwen3-base/config_sentence_transformers.json'}
    import torch,sentence_transformers
    from agents_memory_ledger import client,config,sidecar,core
    assert torch.cuda.is_available() and '3080' in torch.cuda.get_device_name()
    return dict(gpu=torch.cuda.get_device_name(),python=platform.python_version(),package=sha(home/'package.json'),
                versions={k:im.version(k) for k in ['transformers','torch','sentence-transformers','numpy']},
                missing=absent)
if __name__=='__main__':print(check())
