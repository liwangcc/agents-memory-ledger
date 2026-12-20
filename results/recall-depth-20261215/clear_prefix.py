"""Discard only this run's generated prefix shards after matching their signed-off file list."""
import hashlib,sys,json
from pathlib import Path
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
name=sys.argv[1]
assert name in ("06","08","2b")
home=Path.home()
root=(home/"ledger-training/remote-3080" if name=="2b" else home/"ledger-training-20261208")/"depth-20261215"/name
assert root.resolve()==root and root.is_dir()
reg=json.loads((Path(__file__).resolve().parent/name/'lock.json').read_bytes())
assert reg['name']==name and sha(root/'complete.json')==reg['cache']
shards=json.loads((root/"complete.json").read_bytes())['shards']
assert [s['name'] for s in shards]==[f'{i:04}.safetensors' for i in range(915)]
count=total=0
for s in shards:
    p=root/s['name']
    assert p.resolve()==p and p.is_file() and sha(p)==s['sha']
    total+=p.stat().st_size
    p.unlink()
    count+=1
print('removed generated prefix only',name,count,total)
