"""Report full decoder results, with same-host and cross-host paired changes."""
import sys,json
from collections import Counter
from report import a,x,out,project,delta,file_sha
from scenario_b2 import choose
from math import isfinite

pilot=out/'pilot'
reg=x.load(pilot/'fit.json')
assert reg['lock']==file_sha(pilot/'lock.json')=='78a3b4008b4766fca201a2020d54dafbab4a0dd31dbb5367c3cbafbc5fc7db6d'
for name,digest in x.load(pilot/'lock.json')['files'].items():assert file_sha(out/name)==digest
for name,digest in x.load(pilot/'report.json')['sha256'].items():assert file_sha(pilot/name)==digest
live=a.read(x.load(x.out/'wsl-live.json')['logits'])
assert a.details(live)==x.load(out/'report.json')['arms']['live']
summary=dict(policy=x.lock['policy'],receipts={},results={},vs_live={},vs_cache={},same_host={},cross_host={})
arms={}
def scores(rows,merged):
    assert len(rows)==5739 and all(len(v)==8 and all(map(isfinite,v)) for v in rows)
    j,s,internal={},{},{}
    pos=0
    for i,(key,docs,_) in enumerate(x.bundles):
        (j if i<258 else s)[key]={doc:a.gap(line,merged) for doc,line in zip(docs,rows[pos:pos+len(docs)],strict=True)}
        pos+=len(docs)
    assert pos==2807
    internal={row[0]:a.gap(line,merged) for row,line in zip(x.rows,rows[pos:],strict=True)}
    return dict(internal=internal,jdev=j,sdev=s)
def describe(v):
    return [v[k] for k in 'HWZME']
def movement(delta):
    return [delta[split]['total']['changed_set'] for split in a.dev_splits]
def main():
    quick='--partial' in sys.argv
    for device,bits in [('3080',8),('3080',16),('3080',4),('4060',8)]:
        key=f'{device}-{bits}'
        path=out/f'full-{key}.json'
        if quick and not path.exists():continue
        data=x.load(path)
        assert data['bits']==bits and device in data['gpu'] and data['direct_epoch']==2
        assert data['backend']=={16:'bf16',8:'unpack',4:'native'}[bits]
        assert data['fit']==file_sha(pilot/'fit.json') and data['lock']==reg['lock']
        assert data['script']==file_sha(out/'validate.py') and data['batches']==513
        assert data['data']=='8156eaa04e9d068cd06cbb0891d55037bbdf57f48e99d5a90b8f125bc07e49de'
        assert len(data['outputs'])==4
        summary['receipts'][path.name]=file_sha(path)
        cache=x.load(pilot/f'outputs-{bits}.json')
        for merged in [False,True]:
            tag=key+('-merged' if merged else '')
            metrics=[]
            for e,p in enumerate(data['outputs']):
                label=tag+f'-e{e}'
                arm=arms[label]=scores(p,merged)
                detail=a.details(arm)
                j,s=(detail[k]['default'] for k in a.dev_splits)
                rec=dict(epoch=e,old_loss=detail['old_loss'],jdev=j,sdev=s,details=detail)
                if not e:
                    summary['results'][tag]=dict(original=rec,epochs=metrics)
                    if device=='3080':
                        orig=project(x.load(out/f'{key}.json'),merged)
                        summary['results'][tag]['repeat']=delta(orig,arm)
                else:metrics.append(rec)
                if not merged:
                    summary['vs_live'][label]=delta(live,arm)
                    if device=='3080':
                        summary['vs_cache'][label]=delta(scores(cache['outputs'][e],False),arm)
                    print(label,round(detail['old_loss'],7),describe(j),describe(s),'B2 losses recovered',
                        sum(q['where']=='full' for q in detail['locations']),
                        'upper',detail['upper']['W25_Z10']['H'],'sort',detail['jdev']['weakest_target']['wins'],
                        detail['sdev']['same_query_pairs']['wins'],flush=True)
            if not merged:
                selected=choose(metrics,x.lock['live_s'])
                summary['results'][tag]['eligible_epoch']=selected
                print(tag,'eligible',selected,'limits',[m['rejected_by'] for m in metrics],flush=True)
    for epoch in range(4):
        for bits in [4,8]:
            left,right=f'3080-16-e{epoch}',f'3080-{bits}-e{epoch}'
            if left in arms and right in arms:
                summary['same_host'][right]=delta(arms[left],arms[right])
        left,right=f'3080-8-e{epoch}',f'4060-8-e{epoch}'
        if left in arms and right in arms:
            summary['cross_host'][right]=delta(arms[left],arms[right])
    for field in ['same_host','cross_host','vs_cache']:
        print(field,{k:movement(v) for k,v in summary[field].items()})
    if not quick:
        assert len(summary['results'])==8 and len(summary['cross_host'])==4
        (out/'full-report.json').write_bytes((json.dumps(summary,indent=2,allow_nan=False)+'\n').encode())
if __name__=='__main__':main()
