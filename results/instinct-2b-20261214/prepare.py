"""Export only anonymous token IDs, grouped exactly as the frozen development run."""
import hashlib,json,sys
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'instinct-dev-20261214'))
import inputs as x
from transformers import AutoTokenizer
folder,work=map(Path,sys.argv[1:])
tok=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False,padding_side='left')
words=['no','No',' no',' No','yes','Yes',' yes',' Yes']
g=[tok.encode(w,add_special_tokens=False) for w in words]
assert g==[[2083],[2665],[874],[2233],[9405],[9175],[9542],[7179]]
ex=x.rows[0][3]
system=x.head.split("system\n",1)[1].split("<|im_end|>")[0]
assert tok.apply_chat_template([dict(role="system",content=system),
    dict(role="user",content=ex[len(x.head):-len(x.tail)])],tokenize=False,
    add_generation_prompt=True,enable_thinking=False)==ex
assert x.text_sha=='c7679863b74bc38df30d5081f19336a1f1609bfb68c60c55a6bc3aa60950d0ec'
texts=[r[3] for r in x.rows]+[v for k,keys,s in x.bundles for v in s]
ids=tok(texts,add_special_tokens=False,verbose=False)['input_ids']
digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest()
assert digest==x.load(x.out/'wsl-instinct.json')['meta']['ids_sha256']
lengths=[len(keys) for _,keys,seq in x.bundles]
assert len(ids)==5739 and len(lengths)==346 and sum(lengths)==2807
packet=dict(ids=ids,pad=tok.pad_token_id,sections=lengths,words=[v[0] for v in g])
path=work/'dev.json'
path.write_bytes(json.dumps(packet,separators=(',',':')).encode())
print(x.file_sha(path),digest,len(ids),max(map(len,ids)),tok.pad_token_id)
for p in folder.iterdir():
    if p.name in ('config.json','model.safetensors.index.json','tokenizer.json','tokenizer_config.json','chat_template.jinja','README.md'):
        print(p.name,x.file_sha(p))
