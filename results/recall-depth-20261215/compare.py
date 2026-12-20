"""Pair the frozen 398 scores with the earlier labels. Compute differences and exact paired tests."""
from pathlib import Path
import csv,math,json,hashlib
from collections import Counter,defaultdict
here=Path(__file__).resolve().parent
prev=here.parent/'midpoint-validation-20261214'
def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def paired(g,l):
    return min(1,2*sum(math.comb(g+l,i) for i in range(min(g,l)+1))/2**(g+l))
def main():
    spec=read(here/'plan.json')
    assert sha(prev/'independent.csv')==spec['external_labels']
    assert sha(prev/'candidates.json')==read(prev/'lock.json')['candidates']
    with (prev/'independent.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    c=read(prev/'candidates.json')
    prior=read(prev/'unseen-scores.json')['rows']
    assert len(rows)==len(c)==len(prior)==398
    records={}
    for name,bits in [('06',16),('08',16),('2b',16),('2b',8)]:
        path=here/name/f'external-{bits}.json'
        if not path.is_file():continue
        rec=read(path)
        assert rec['adapter']==sha(path.parent/'e2.safetensors')
        assert rec['epoch']==spec['primary_epoch']==2 and len(rec['rows'])==398
        assert rec['script']==sha(here/'external.py') and rec['plan']==sha(here/'plan.json')
        records[name+'-'+str(bits)]=rec['rows']
    scores=defaultdict(lambda:defaultdict(Counter))
    details=[]
    for i,(r,doc,ref) in enumerate(zip(rows,c,prior,strict=True)):
        assert r['id']==doc['id']==ref['id']
        gold=set(r['gold'].split())
        gaps=dict(live=ref["pair"]["judge"]["scores"])
        for arm,v in records.items():
            assert r['id']==v[i]['id']
            gaps[arm]=v[i]['gap']
        values={}
        for k,z in gaps.items():
            assert len(z)==len(doc['refs'])==20 and all(map(math.isfinite,z))
            order=sorted(range(20),key=z.__getitem__,reverse=True)
            ranks=[n for n,j in enumerate(order,1) if doc['refs'][j] in gold]
            if k=='live':assert ranks==list(map(int,r['judge_ranks'].split()))
            first=min(ranks or [21])
            got=sum(p<=5 for p in ranks)
            val=values[k]={'first':int(first==1),'hit':int(got>0),'full':int(got==len(gold)),
                           'rr':1/first if first<=20 else 0,'recall':got/len(gold),'n':1}
            for key in ('first','hit','full'):
                val['gain_'+key]=int(val[key]>values['live'][key])
                val['loss_'+key]=int(val[key]<values['live'][key])
            for group in ('all',r['kind']):scores[k][group].update(val)
            details.append(dict(id=r['id'],kind=r['kind'],arm=k,first=first if ranks else None,hit=val['hit'],full=val['full']))
    for name,sets in scores.items():
        for v in sets.values():
            for key in ('first','hit','full'):v[key+'_p']=paired(v['gain_'+key],v['loss_'+key])
            for key in ('rr','recall'):v[key]/=v['n']
        print(name,dict(sets['all']))
    baseline=scores['live']['all']
    assert (baseline['first'],baseline['hit'],baseline['full'])==(247,355,261)
    with (here/'rank.csv').open('w',newline='',encoding='utf8') as out:
        w=csv.DictWriter(out,fieldnames=list(details[0]))
        w.writeheader()
        w.writerows(details)
    (here/'rank.json').write_text(json.dumps(scores,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':main()
