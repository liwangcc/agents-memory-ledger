"""Verify B2 training SHA and batch order, tokenize the exact prompts for 2B. No dev row in packet."""
import sys,hashlib,json
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'instinct-dev-20261214'))
import inputs as inp
import scenario_fit as fit
from transformers import AutoTokenizer
from v4_data import file_sha
folder,work=map(Path,sys.argv[1:])
ans,rows,src,schedules=fit.checked(inp.base,inp.lock)
subset=[(i,r) for i,r in enumerate(rows) if not r.dev]
keys={i:k for k,(i,r) in enumerate(subset)}
assert len(keys)==29265 and all(r.task=="judge" for i,r in subset)
plans=[[[keys[i] for i in b] for b in plan] for plan in schedules]
assert all(sorted(i for b in plan for i in b)==list(range(29265)) for plan in plans)
tok=AutoTokenizer.from_pretrained(folder,trust_remote_code=False,local_files_only=True)
texts=ans.tokenizer.batch_decode([r.ids for i,r in subset],skip_special_tokens=False,clean_up_tokenization_spaces=False)
encoded=ans.tokenizer(texts,add_special_tokens=False,verbose=False)['input_ids']
assert all(r.ids==s for (_,r),s in zip(subset,encoded,strict=True))
ids=tok(texts,add_special_tokens=False,verbose=False)['input_ids']
assert max(map(len,ids))<=512 and all(t.startswith(inp.head) and t.endswith(inp.tail) for t in texts)
y=[r.target for i,r in subset]
packet=work/'train.json'
packet.write_bytes(json.dumps(dict(ids=ids,y=y,plans=plans,pad=tok.pad_token_id),separators=(',',':')).encode())
reg=dict(orig=inp.prev['lock_sha256'],sha256=file_sha(packet),tokens=max(map(len,ids)),rows=len(ids),ones=sum(y),
         schedules=src["schedule"],script=file_sha(Path(__file__)),encoded=src["encoded_rows_sha256"]["train"])
(out/'train-input.json').write_bytes((json.dumps(reg,indent=2)+'\n').encode())
print(reg)
