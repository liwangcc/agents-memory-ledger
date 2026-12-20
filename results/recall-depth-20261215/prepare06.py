"""Reconstruct B2 Qwen3-0.6B packets from the original rows and verify against both Instinct runs."""
import os,sys,json
from pathlib import Path
os.environ.update(TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",OMP_NUM_THREADS="3")
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"instinct-dev-20261214"))
import inputs as x
from transformers import AutoTokenizer
import scenario_fit as fit
from v4_data import file_sha
assets=Path(os.environ["LOCALAPPDATA"])/"ledger-eval"
cache=assets/"depth-06-20261215"
old=assets/"compare-2b-20261214"
inst=AutoTokenizer.from_pretrained(assets/"instinct-0.8b-ca19763",local_files_only=True,trust_remote_code=False)
ans,rows,src,schedules=fit.checked(x.base,x.lock)
sub=[(i,r) for i,r in enumerate(rows) if not r.dev]
indices={i:k for k,(i,_) in enumerate(sub)}
seq=[r.ids for _,r in sub]
train=x.load(old/"train.json","cfd951d89b14c348e3723ab643c7292dce8ccff7d210fa239611726b0bf2ec9d")
assert train["plans"]==[[[indices[i] for i in b] for b in plan] for plan in schedules]
assert train["y"]==[r.target for _,r in sub]
texts=ans.tokenizer.batch_decode(seq,skip_special_tokens=False,clean_up_tokenization_spaces=False)
assert inst(texts,add_special_tokens=False,verbose=False)["input_ids"]==train['ids']
train.update(ids=seq,pad=ans.tokenizer.pad_token_id)
dev=x.load(old/"dev.json","8156eaa04e9d068cd06cbb0891d55037bbdf57f48e99d5a90b8f125bc07e49de")
texts=[r[3] for r in x.rows]+[v for k,keys,s in x.bundles for v in s]
assert inst(texts,add_special_tokens=False,verbose=False)["input_ids"]==dev["ids"]
dev.update(ids=ans.tokenizer(texts,add_special_tokens=False,verbose=False)["input_ids"],pad=train["pad"],words=ans.ids)
assert x.verify_internal(ans.tokenizer)==dev["ids"][:2932]
cache.mkdir(exist_ok=True)
origin=dict(script=file_sha(Path(__file__)),parent=x.prev["lock_sha256"],words=ans.ids)
for key,p in (("train",train),("dev",dev)):
    path=cache/(key+".json")
    data=json.dumps(p,separators=(',',':')).encode()
    if path.exists():assert path.read_bytes()==data
    else:path.write_bytes(data)
    origin[key]=file_sha(path)
(cache/"origin.json").write_text(json.dumps(origin,indent=2),encoding="utf8")
print(origin)
