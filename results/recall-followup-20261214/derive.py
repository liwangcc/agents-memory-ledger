"""Generate a standalone, byte-comparable copy of the B2 optimizer and scoring loop."""
from pathlib import Path
import hashlib
import json
here=Path(__file__).resolve().parent
root=here.parents[1]
lock=root/'training/recall/scenario-v1/b2/selection-lock-4060.json'
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(lock)=='0743acc9b83b43604656afaa6dafd29cd1430b02f90b1932a7e2de93ccaaae53'
reg=json.loads(lock.read_bytes())
def original(name):
    f='training/scenario_'+name+'.py'
    src=root/f
    assert digest(src)==(reg['trainer_files']|reg['local_files'])[f]
    return src.read_text(encoding='utf8')
def change(blob,old,new,n=1):
    assert blob.count(old)==n,old
    return blob.replace(old,new)
def derive():
    s=original('fit').split('if __name__ == "__main__":')[0].rstrip()
    s=change(s,'lr=t.RATE','lr=1e-4',2)
    s=change(s,'variant="b2"','variant="b2-half-development"')
    s=change(s,'LOCK = B2 / "selection-lock.json"','LOCK = Path(__file__).resolve().parent / "half-lock.json"')
    s=change(s,'"""B2 training runner. The optimizer loop is byte-checked against the immutable B1 recipe."""',
        '"""Generated diagnostic control. Only optimizer difference from B2 is the learning rate."""')
    p=original('pipeline')
    p=p[p.index('def verify_run('):p.index('if __name__ == "__main__":')].rstrip()
    p=change(p,'meta["variant"] == "b2"','meta["variant"] == "b2-half-development" and meta["hyperparameters"] == load(LOCK)["hyperparameters"]')
    p=change(p,'not an official B2 run','invalid half-rate run')
    p=change(p,'lock = verify_lock()','lock = flow.verify_lock()')
    p=change(p,'j, scene = questions(','j, scene = flow.questions(')
    p=change(p,'status="FROZEN"','status="DEV_ONLY"')
    return (s+'\n\n\nimport shutil\nimport scenario_pipeline as flow\nfrom scenario_pipeline import s, metrics, fit\n\n\n'+p+'\n').encode()
if __name__=='__main__':
    with (here/'control.py').open('xb') as f:f.write(derive())
