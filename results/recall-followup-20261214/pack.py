"""Build a dedicated offline benchmark copy. Export only fixture text and IDs, no labels or reader replies."""
from pathlib import Path
import sys,hashlib,json,zipfile,os
here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path[:0]=[str(root/'src'),str(root/'benchmarks')]
import snowballstemmer
from locomo_local import prepare
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(f,obj):
    f.write_bytes((json.dumps(obj,ensure_ascii=False,indent=2)+'\n').encode())
source=Path(sys.argv[1])
assert sha(source)=='79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4'
samples=[]
for sample in json.loads(source.read_bytes()):
    f=prepare(sample)
    f['queries']=[dict(id=q['id'],text=q['text']) for q in f['queries']]
    samples.append(f)
assert sum(len(f['queries']) for f in samples)==1986
vendor=root.parent/'hermes-optimization/vendor/models'
mapping={'qwen3-base':'qwen3-reranker-0.6b','bge-m3':'bge-m3'}
items={}
for base in [root/'src/agents_memory_ledger',Path(snowballstemmer.__file__).parent]:
    for p in base.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':
            items[p.relative_to(base.parent).as_posix()]=p
for key in ['models/recall-lora/adapter.safetensors','models/keep-lora/adapter_model.safetensors','models/keep-lora/adapter_config.json']:
    items[key]=root/key
with zipfile.ZipFile(Path(sys.argv[2]),'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for k,p in items.items():z.write(p,k)
    z.writestr('samples.json',json.dumps(samples,ensure_ascii=False).encode())
with zipfile.ZipFile(Path(sys.argv[2]),'r') as z:
    files={n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
model={}
for remote,local in mapping.items():
    for p in (vendor/local).rglob('*'):
        if p.is_file() and p.suffix in ('.json','.model','.safetensors','.bin','.txt') and '.cache' not in p.parts:
            model[remote+'/'+p.relative_to(vendor/local).as_posix()]=sha(p)
d=dict(files=files,models=model,data=sha(source),launcher=sha(Path(__file__)),archive=sha(Path(sys.argv[2])))
write(here/'package.json',d)
print('packaged',len(files),'files',len(model),'model files',d['archive'])
