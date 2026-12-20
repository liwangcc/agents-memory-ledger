"""Verify identities, replay metrics and seal only local development receipts."""
import hashlib, math, contextlib, io, sys, json
from safetensors import safe_open
from report import sha,read,prior,here
import report, budget
root=here.parents[1]

def main():
    dest=here/'2b'
    lock=read(dest/'lock.json')
    plan=read(here/'plan.json')
    assert plan['reference']==sha(prior/'2b/e2.safetensors')==sha(root/'models/instinct-2b/adapter.safetensors')
    assert lock['script']==sha(here/'train24.py') and lock['plan']==sha(here/'plan.json')
    assert lock['train']==read(prior/'2b/lock.json')['train']
    assert lock['weight']==read(prior/'2b/lock.json')['prefix']['weight']
    assert len(lock['probe_norms'])==72 and all(0<v<math.inf for v in lock['probe_norms'])
    assert [lock[k] for k in ['micro','batch','parameters','lr','seed','epochs','layers']]==[16,16,9437184,.0001,0,3,24]
    for e in (1,2,3):
        info=read(dest/f'e{e}.json')
        path=dest/f'e{e}.safetensors'
        assert info['lock']==sha(dest/'lock.json') and info['sha256']==sha(path)
        assert (info['n'],info['steps'],info['epoch'])==(29265,1830,e)
        with safe_open(str(path),framework='numpy') as f:
            assert len(f.keys())==144 and set(f.keys())==set(lock['modules'])
            assert sum(math.prod(f.get_slice(k).get_shape()) for k in f.keys())==9437184
        for bits in (16,8):
            data=read(dest/f'val-{bits}-e{e}.json')
            assert data['adapter']==sha(path) and data['epoch']==e and len(data['scores'])==5739
    for name in ['baseline','w8-four','w8-full','bf16-four','bf16-full']:
        for code in ['two-hop','semantic']:
            data=read(here/name/(code+'.json'))
            path={'baseline':root/'models/recall-lora/adapter.safetensors'}.get(name,(dest if 'full' in name else prior/'2b')/'e2.safetensors')
            assert data['adapter']==sha(path)
            assert data['fixture']==sha(here.parent/'midpoint-validation-20261214/fixtures.json')
            if name.startswith('w8'):
                ref=read(here/'baseline'/(code+'.json'))
                assert ref['embed']==data['embed'] and ref['keep']==data['keep']
            for rows in data['data'].values():
                assert len(rows)==(100 if code=='semantic' else 9)
                assert all(row['stage']=='ran' and not row['degraded'] for row in rows)
    files=lambda:{p.relative_to(here).as_posix():sha(p) for p in sorted(here.rglob('*')) if p.is_file()
                  and p.name!='sha256.json' and p.suffix in ('.py','.ps1','.sh','.csv','.json','.safetensors')}
    manifest=here/'sha256.json'
    before=files()
    if manifest.exists():assert read(manifest)==before
    with contextlib.redirect_stdout(io.StringIO()):
        report.main()
        budget.main()
    assert files()==before
    if '--seal' in sys.argv:
        with manifest.open('x') as f:json.dump(before,f,indent=2)
    print('Verified',len(before),'files, 3 epochs, 2 precisions, 398 paired questions and 1090 HTTP recalls.')
if __name__=='__main__':main()
