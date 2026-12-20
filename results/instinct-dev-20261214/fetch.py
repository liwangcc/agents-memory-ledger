"""Download the previously inspected public Instinct revision, without remote code."""
from pathlib import Path
import concurrent.futures as jobs
import hashlib
import json
import sys
import time
import requests

prior = json.loads((Path(__file__).resolve().parent.parent/'recall-audit-20261214/template.json').read_bytes())
assert prior['revision'] == 'ca19763f16090ee680b66c0964e18c1bbed3659a'
url = f"https://huggingface.co/{prior['repo']}/resolve/{prior['revision']}/"
weight = 'model.safetensors-00001-of-00001.safetensors'
size = 1746942632
files = {weight: '3ea8b474c562e9786835eb63e442401f5d5ebe28ad173c656c07703a88438bf2', **prior['files']}
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def fetch(name):
    path = out/name
    if path.is_file():
        assert sha(path) == files[name]
        return
    tmp = out/(name+'.part')
    for retry in range(7):
        start = tmp.stat().st_size if tmp.exists() and name == weight else 0
        if name == weight and start == size:
            break
        try:
            with requests.get(url + name, stream=True, timeout=(20, 65),
                              headers={'Range':f'bytes={start}-'} if start else {}) as r:
                print(name, r.status_code, start, r.headers.get('Content-Range'),flush=True)
                r.raise_for_status()
                if r.status_code == 206:
                    assert r.headers['Content-Range'].startswith(f'bytes {start}-')
                with tmp.open('ab' if r.status_code == 206 and start else 'wb') as f:
                    for chunk in r.iter_content(1024*1024):
                        f.write(chunk)
                        if f.tell() % (128*1024**2) == 0:
                            print(f.tell()//1024**2,'MiB',flush=True)
                if name != weight or tmp.stat().st_size == size:
                    break
        except requests.RequestException as e:
            print(name,type(e).__name__,flush=True)
            time.sleep(1+retry)
    assert sha(tmp) == files[name], name
    tmp.rename(path)
    print('verified',name,flush=True)


with jobs.ThreadPoolExecutor(5) as pool:
    list(pool.map(fetch,files))
print('verified all')
