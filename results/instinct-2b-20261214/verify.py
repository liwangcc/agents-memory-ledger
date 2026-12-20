"""Offline independent checks against B2's original scoring and loss functions."""
from pathlib import Path
import math,sys,json,hashlib
from collections import Counter
from itertools import chain
import numpy as np
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'instinct-dev-20261214'))
import inputs as x
from scenario_b2 import s_metrics,POLICY
from scenario_select import j_metrics
from v4_data import file_sha

def check(rows,r,merged):
    def logit(v):
        assert len(v)==8 and all(math.isfinite(i) for i in v)
        if not merged:return v[4]-v[0]
        p=np.exp(np.array(v)-max(v))
        return math.log(p[4:].sum()/p[:4].sum())
    values=list(map(logit,rows))
    assert len(values)==5739
    old=[math.log1p(math.exp((1-2*y)*v)) for (k,y,_,_),v in zip(x.rows,values[2807:],strict=True) if k.startswith('lib_')]
    assert len(old)==2592 and abs(math.fsum(old)/2592-r['old_loss'])<1e-12
    pos=0
    for label,group,fn in [('jdev',x.j,j_metrics),('sdev',x.s,s_metrics)]:
        scores={}
        for row in group:
            docs=[item['key'] for item in row['docs']]
            scores[row['key']]=dict(zip(docs,values[pos:pos+len(docs)],strict=True))
            pos+=len(docs)
        metrics,trace=fn(group,scores)
        assert all(r[label][k]==v for k,v in metrics.items())
        assert r[label]['Z']==sum(not row['targets'] and bool(trace[row['key']]['full']) for row in group)
        if label=='jdev':
            for value in r['details']['locations']:
                t=trace[value['key']]
                d=value['target']
                assert value['where']==('full' if d in t['full'][:5] else 'tail' if d in t['full'] else
                                        'pointer' if d in t['pointers'] else 'absent')
    assert pos==2807

summary=x.load(out/'full-report.json')
zero=x.load(out/'report.json')
actual=x.load(out/'native-report.json')
assert all(file_sha(out/k)==v for k,v in (zero['receipt_sha256']|summary['receipts']).items())
assert len(zero['receipt_sha256'])==6 and len(summary['receipts'])==4
assert all(file_sha(out/'pilot'/k)==v for k,v in x.load(out/'pilot/report.json')['sha256'].items())
assert file_sha(out/'pilot/lock.json')=='78a3b4008b4766fca201a2020d54dafbab4a0dd31dbb5367c3cbafbc5fc7db6d'
assert all(file_sha(out/k)==v for k,v in x.load(out/'pilot/lock.json')['files'].items())
assert x.load(out/'pilot/lock.json')['train']['schedules']==x.lock['inputs']['schedule']
assert len(summary['results'])==8
for k,g in summary['results'].items():
    device,bits,*merged=k.split('-')
    raw=x.load(out/f'full-{device}-{bits}.json')
    assert raw['script']==file_sha(out/'validate.py')
    assert len(g['epochs'])==3
    for epoch,(p,r) in enumerate(zip(raw['outputs'],[g['original'],*g['epochs']],strict=True)):
        assert epoch==r['epoch']
        check(p,r,bool(merged))
        if epoch and not merged:
            assert r['old_loss']>POLICY['old_loss_max'] and 'old_dev_loss' in r['rejected_by']
    if not merged:assert g['eligible_epoch'] is None
    if device=='3080':
        ref=x.load(out/f'{device}-{bits}.json')
        raw0=[line for i in range(346) for line in ref['groups'][str(i)]]+ref['internal']
        assert raw0==raw['outputs'][0],k
        for split in ['jdev','sdev']:
            assert g['original'][split]==zero['arms'][k][split]['default']
for key in ('live','8','4'):
    raw=x.load(out/f'native-{key}.json',actual[key]['sha256'])
    assert raw['meta']['script']==file_sha(out/'native.py')
    for split,n in [('jdev',61),('sdev',25)]:
        ms=[t for k,t in raw['ms'].items() if (int(k)<258)==(split=='jdev')]
        assert len(ms)==n and min(ms)>0
        assert np.allclose(np.percentile(ms,[50,95]),[actual[key][split][w] for w in ('p50','p95')])
if (out/'sha256.json').exists():
    hashes=x.load(out/'sha256.json')
    for k,v in hashes.items():assert file_sha(out/k)==v,k
    print('SHA-256 verified for',len(hashes),'files')
print('Verified 32 full replays, 3 original score arrays, 12 diagnostic decisions and 3 paired Windows runs.')
