"""Replay 24-layer development and evidence ranking with the prior scoring code."""
import csv, hashlib, sys, math, json
from pathlib import Path
from collections import Counter
here=Path(__file__).resolve().parent
prior=here.parent/'recall-depth-20261215'
sys.path.insert(0,str(prior))
import calibrate as c
import joint, compare
from http_summary import summarize

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def score(gaps):
    arm=c.decode(gaps)
    row=c.evaluate(arm)
    row['joint']=joint.run(arm)
    for label in [0,1]:
        vals=[math.log1p(math.exp((1-2*y)*arm["internal"][k])) for k,y in c.a.old.items() if y==label]
        row[f'old_{label}']=[len(vals),sum(vals)/len(vals)]
    return row
def metrics():
    dest=here/'2b'
    val={}
    for bits in (16,8):
        key='4L-'+str(bits)
        p=prior/'2b'/f'val-{bits}.json'
        val[key]=score(read(p)['scores'][2])
        assert val[key]['loss']==read(prior/'calibration.json')[f'2b-4L-{bits}-e2']['loss']
        for e in [1,2,3]:
            path=dest/f'val-{bits}-e{e}.json'
            if not path.exists():continue
            rec=read(path)
            assert rec['adapter']==sha(dest/f'e{e}.safetensors') and rec['script']==sha(here/'evaluate.py')
            assert rec['plan']==sha(here/'plan.json') and rec['lock']==sha(dest/'lock.json') and rec['batches']==513
            assert rec['data']==read(p)['data'] and (rec['epoch'],rec['bits'])==(e,bits)
            val[f'24L-{bits}-e{e}']=score(rec['scores'])
    for p in sorted(here.glob('windows-*-e?.json')):
        rec=read(p)
        ck=(prior if rec['depth']==4 else here)/'2b'/('e%d.safetensors'%rec['epoch'])
        assert sha(ck)==rec['adapter']
        val[p.stem]=score(rec['scores'])
    for k,r in val.items():
        print(k,round(r['loss'],6),r['wins'],*['/'.join(str(r[name][z]) for z in 'HWZME') for name in ['default','default_s','cv']])
    return val
def external():
    prev=compare.prev
    assert sha(prev/'independent.csv')==read(prior/'plan.json')['external_labels']
    assert sha(prev/'candidates.json')==read(prev/'lock.json')['candidates']
    with (prev/'independent.csv').open(encoding='utf-8-sig') as f:labels=list(csv.DictReader(f))
    candidates=read(prev/'candidates.json')
    assert len(labels)==len(candidates)==398
    summary={}
    for bits in (16,8,'windows'):
        win=bits=='windows'
        p=here/'ext-windows-24.json' if win else here/'2b'/f'external-{bits}.json'
        if not p.exists():continue
        rec=read(p)
        baseline=read(here/'ext-windows-4.json') if win else read(prior/'2b'/p.name)
        assert rec['epoch']==baseline['epoch']==2 and rec['input']==baseline['input']
        if win:
            assert rec['script']==sha(here/'windows_ext.py')==baseline['script']
        else:
            assert rec['bits']==bits and rec['plan']==sha(here/'plan.json') and rec['script']==sha(here/'evaluate.py')
        assert rec['adapter']==sha(here/'2b/e2.safetensors')
        assert baseline['adapter']==sha(prior/'2b/e2.safetensors')
        for d in (4,24):
            rows=(rec if d==24 else baseline)['rows']
            counter=Counter()
            for q,item,row in zip(labels,candidates,rows,strict=True):
                assert q['id']==item['id']==row['id']
                gold=set(q['gold'].split())
                scores=row['gap']
                assert len(scores)==len(item['refs'])==20 and all(map(math.isfinite,scores))
                refs=[item['refs'][i] for i in sorted(range(20),key=scores.__getitem__,reverse=True)]
                found=gold&set(refs[:5])
                counter.update(n=1,first=int(refs[0] in gold),hit=int(bool(found)),full=int(found==gold),recall=len(found)/len(gold))
            counter['recall']/=len(labels)
            summary[f'{d}L-{bits}']=dict(counter)
            print(d,bits,dict(counter))
    return summary
def main():
    result=dict(dev=metrics(),external=external(),service={})
    for tag in ('baseline','w8-four','w8-full','bf16-four','bf16-full'):
        if (here/tag/'two-hop.json').exists():result['service'][tag]=summarize(tag)
    (here/'report.json').write_text(json.dumps(result,allow_nan=False,indent=2),encoding='utf8')
if __name__=='__main__':main()
