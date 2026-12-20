"""Pinned model download with strict byte range and digest checks."""
import concurrent.futures
from pathlib import Path
import sys,time,hashlib,json
import requests
repo='srpone/zoowork-instinct-reranker-2b'
rev='37e8252adbae8b5c3cf41d8195a031f5d2da0398'
weight='model.safetensors-00001-of-00001.safetensors'
size=4548221520
expected='9d1a9edc371dd1dd1b067c1302c99122b70132cb1e7d7db029047508c8028a26'
url=f'https://huggingface.co/{repo}/resolve/{rev}/'
folder=Path(sys.argv[1])
folder.mkdir(exist_ok=True,parents=True)
def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def download(key):
    if isinstance(key,int):
        p=folder/f'chunk-{key:010d}'
        n=weight
        end=min(key+16*2**20,size)-1
        if p.exists() and p.stat().st_size==end-key+1:
            return p
        headers={"Range":f"bytes={key}-{end}"}
    else:
        p=folder/key
        n=key
        headers={}
    for attempt in range(7):
        try:
            with requests.get(url+n,headers=headers,stream=True,timeout=(20,90)) as r:
                r.raise_for_status()
                if headers:
                    assert r.status_code==206 and r.headers.get('Content-Range')==f'bytes {key}-{end}/{size}'
                b=r.content
                if headers:
                    assert len(b)==end-key+1
                else:
                    assert len(b)==info[n]['size']
                    if 'lfs' in info[n]:
                        assert hashlib.sha256(b).hexdigest()==info[n]['lfs']['sha256']
                    else:
                        assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==info[n]['blobId']
                p.write_bytes(b)
                return p
        except (requests.RequestException,AssertionError) as e:
            print(key,type(e).__name__,attempt,flush=True)
            time.sleep(2+attempt)
    raise RuntimeError(key)
r=requests.get(f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true',timeout=30)
r.raise_for_status()
assert r.json()['sha']==rev
info={s['rfilename']:s for s in r.json()['siblings']}
assert info[weight]['size']==size and info[weight]['lfs']['sha256']==expected
target=folder/weight
names=['config.json','model.safetensors.index.json','README.md','tokenizer.json','tokenizer_config.json','chat_template.jinja','LICENSE']
with concurrent.futures.ThreadPoolExecutor(9) as pool:
    list(pool.map(download,names))
    print('verified config and tokenizer',flush=True)
    if not target.exists():
        queue=[pool.submit(download,k) for k in range(0,size,16*2**20)]
        for count,f in enumerate(concurrent.futures.as_completed(queue),1):
            f.result()
            if count%12==0 or count==1:print(count,len(queue),flush=True)
        tmp=folder/(weight+'.part')
        with tmp.open("wb") as w:
            for f in queue:w.write(f.result().read_bytes())
        assert sha(tmp)==expected
        tmp.rename(target)
        for f in queue:f.result().unlink()
assert sha(target)==expected
print(expected,flush=True)
