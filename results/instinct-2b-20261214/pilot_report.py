"""Recompute the 2B diagnostic trial using original B2 selection limits. No blind sets."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from report import a,x,out,project,delta,file_sha
from scenario_b2 import choose

folder=out/'pilot'
lock=x.load(folder/'lock.json','78a3b4008b4766fca201a2020d54dafbab4a0dd31dbb5367c3cbafbc5fc7db6d')
for k,d in lock['files'].items():assert file_sha(out/k)==d
fit=x.load(folder/'fit.json')
assert fit['lock']==file_sha(folder/'lock.json')
assert lock['train']['schedules']==x.lock['inputs']['schedule'] and lock['train']['orig']==x.prev['lock_sha256']
assert sum(q['n'] for q in fit['shards'].values())==29265
assert all(file_sha(folder/f'e{e}.safetensors')==step['sha256'] for e,step in enumerate(fit['steps'],1))
assert fit['parameters']==393216 and len(fit['steps'])==3
raw=x.load(out/'report.json')
all_scores={}
report=dict(policy=x.lock['policy'],lock=fit['lock'],results={},comparisons={},checks={})

def unpack(pred,merge):
    assert len(pred)==5739
    data={'jdev':{},'sdev':{},'internal':{}}
    idx=0
    for i,(k,keys,_) in enumerate(x.bundles):
        data['jdev' if i<258 else 'sdev'][k]={d:a.gap(v,merge) for d,v in zip(keys,pred[idx:idx+len(keys)],strict=True)}
        idx+=len(keys)
    assert idx==2807
    data['internal']={r[0]:a.gap(v,merge) for r,v in zip(x.rows,pred[idx:],strict=True)}
    return data

for bits in (16,8,4):
    obj=x.load(folder/f'outputs-{bits}.json')
    ref=out/('bf16-repeat.json' if bits==16 else f'3080-{bits}.json')
    rec=x.load(ref,obj['sha'])
    assert obj['bits']==bits and obj['lock']==fit['lock'] and len(obj['outputs'])==4
    for merge in (False,True):
        name=str(bits)+('-merged' if merge else '')
        original=project(rec,merge)
        chk=delta(original,unpack(obj['outputs'][0],merge))
        if bits==16:
            base=project(x.load(out/'3080-16.json'),merge)
            chk['repeat']=delta(base,original)
        report['checks'][name]=dict(drift=obj['drift'],check=chk)
        print('replay',name,'flips',chk['strict']['raw_sign_flip'],'changed sets',
              [chk[split]['total']['changed_set'] for split in a.dev_splits])
        metrics=[]
        for epoch,pred in enumerate(obj['outputs'][1:],1):
            key=f'{name}-e{epoch}'
            arm=all_scores[key]=unpack(pred,merge)
            result=a.details(arm)
            metrics.append(dict(epoch=epoch,old_loss=result['old_loss'],jdev=result['jdev']['default'],
                sdev=result['sdev']['default'],details=result))
        chosen=choose(metrics,x.lock['live_s']) if not merge else None
        report['results'][name]=dict(epochs=metrics,eligible_epoch=chosen)
        for m in metrics:
            print(name,m['epoch'],round(m['old_loss'],6),[m['jdev'][k] for k in 'HWZME'],
                  [m['sdev'][k] for k in 'HWZME'],m['details']['upper']['W25_Z10']['H'],m.get('rejected_by',[]))
    if bits!=16:
        for epoch in [1,2,3]:
            k=f'{bits}-e{epoch}'
            report['comparisons'][k]=delta(all_scores[f'16-e{epoch}'],all_scores[k])
report['sha256']={p.name:file_sha(p) for p in sorted(folder.iterdir()) if p.is_file() and p.name!='report.json'}
(folder/'report.json').write_bytes((json.dumps(report,indent=2,allow_nan=False)+'\n').encode())
