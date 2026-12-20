"""Tokenize the previous label-free LongMemEval-S candidates, outside this repository."""
from pathlib import Path
import json,sys,os,hashlib
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'instinct-dev-20261214'))
import inputs as x
from transformers import AutoTokenizer
assets=Path(os.environ["LOCALAPPDATA"])/'ledger-eval'
src=assets/'midpoint-validation-20261214/unseen.json'
raw=x.load(src,x.load(here/'plan.json')['external_inputs'])
assert len(raw)==398 and all(len(q['docs'])==20 for q in raw)
texts=[x.prompt(q['q'],doc) for q in raw for doc in q['docs']]
for name,path in [('06',x.base),('35',assets/'instinct-2b-37e8252')]:
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    ids=tok(texts,add_special_tokens=False,verbose=False)['input_ids']
    assert len(ids)==7960
    packet=dict(ids=ids,pad=tok.pad_token_id,refs=[q['id'] for q in raw])
    data=json.dumps(packet,separators=(',',':')).encode()
    target=assets/f'depth-ext-{name}.json'
    if target.exists():assert target.read_bytes()==data
    else:target.write_bytes(data)
    print(name,x.file_sha(target),max(map(len,ids)),flush=True)
