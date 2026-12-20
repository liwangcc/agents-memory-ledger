"""Group out translations for calibration, transfer the J-only fit to S. No weights or service edits."""
from pathlib import Path
import sys,math,json,hashlib,csv
from unittest.mock import patch
from collections import Counter
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"instinct-dev-20261214"))
import analyze as a
from analyze import x,rule,replay
old=here.parent/"instinct-2b-20261214"
prior=here.parent/"recall-followup-20261214"
J,S=x.j,x.s
def decode(gaps):
    assert len(gaps)==5739 and all(map(math.isfinite,gaps))
    arm={"jdev":{},"sdev":{},"internal":{}}
    i=0
    for n,(k,docs,_) in enumerate(x.bundles):
        arm["jdev" if n<258 else "sdev"][k]=dict(zip(docs,gaps[i:i+len(docs)],strict=True))
        i+=len(docs)
    assert i==2807
    arm['internal']={r[0]:v for r,v in zip(x.rows,gaps[i:],strict=True)}
    return arm
def arms():
    yield 'live',a.archived
    yield '06-all',x.load(prior/'half-4060/selection/epoch-2.json')
    for tag,path in [('08-last',prior/'small/full.json'),('2b-last',old/'full-3080-16.json'),('2b-last-w8',old/'full-3080-8.json')]:
        raw=x.load(path)['outputs']
        for epoch in (0,2):
            yield (tag if epoch else tag.replace('last','zero')),decode([a.gap(v,False) for v in raw[epoch]])
    for name in ('06','08','2b'):
        for bits in (16,8):
            p=here/name/f'val-{bits}.json'
            if not p.exists():continue
            record=x.load(p)
            assert record['bits']==bits and record['lock']==x.file_sha(p.parent/'lock.json')
            assert record['script']==x.file_sha(here/'val.py')
            for epoch in [1,2,3]:
                assert record['epochs'][str(epoch)]==x.file_sha(p.parent/f'e{epoch}.safetensors')
                yield f'{name}-4L-{bits}-e{epoch}',decode(record['scores'][epoch])
def group(r):
    bank,language,q=r['key'].split('|')
    return bank+'|'+q
def fold(r):
    return int(hashlib.sha256(group(r).encode()).hexdigest(),16)%5
# Same keep/add. Learn only the size of the two bonuses and a shared cut. Include current settings exactly.
grid=[(w,c,float(t)) for w in (1,.5,0) for c in (1,.5,0) for t in np.arange(-3.,4.01,.125)]
def probability(val,w,c,wf,cf):
    return 1/(1+math.exp(-(rule._STRICT*val+rule._WORDS*w*wf+rule._CLOSEST*c*cf+rule._BIAS)))
def cut(t):
    return probability(t,False,False,0,0)
base=(1,1,(math.log(.2/.8)-rule._BIAS)/rule._STRICT)
grid=[base]+grid+[(1,1,100)]
def apply(rows,scores,cfg,trace=None):
    wf,cf,t=cfg
    p=.2 if cfg==base else cut(t)
    with patch.object(rule,'_WORDS',rule._WORDS*wf),patch.object(rule,'_CLOSEST',rule._CLOSEST*cf),patch.object(rule,'ADD',p),patch.object(rule,'KEEP',p):
        return replay(rows,scores,trace=trace)
def matrix(rows,scores):
    # All candidates have a single threshold. Among eligible candidates take seven, score top five.
    mat=np.zeros((len(rows),len(grid),5),dtype=np.int16)
    w,c,t=np.asarray(grid).T
    for i,r in enumerate(rows):
        d=[u for u in r['docs'] if u['key'] in r['base'] or (r['ask'] and u['addable'])]
        target=set(r["targets"])
        if not d:
            mat[i,:,4]=int(not target)
            continue
        fields=np.array([[scores[r["key"]][v["key"]],int(v['words']),int(v['rank']==0)] for v in d])
        z=fields[:,0][None,:]*rule._STRICT+fields[:,1][None,:]*w[:,None]*rule._WORDS+fields[:,2][None,:]*c[:,None]*rule._CLOSEST
        idx=np.argsort(-z,axis=1,kind="stable")[:,:7]
        valid=np.take_along_axis(z,idx,axis=1)>=t[:,None]*rule._STRICT
        hits=np.array([v['key'] in target for v in d])[idx]&valid
        bad=np.array([v['key'] not in target and v['key'] not in r.get('ok',[]) for v in d])[idx]&valid
        top=hits[:,:5].sum(1)
        mat[i]=np.column_stack([top>0,bad.sum(1),bad.any(1)&(not target),(top==len(target))&(len(target)>1),(top==len(target))&~bad.any(1)])
    return mat
def fit(mat,rows,scores,sel):
    sub=[r for r,ok in zip(rows,sel) if ok]
    values=mat[sel].sum(0)
    wl=25*len(sub)//258
    zl=10*sum(not r['targets'] for r in sub)//123
    options=[i for i,(_,w,z,_,_) in enumerate(values) if w<=wl and z<=zl]
    def quality(i):
        h,w,z,m,e=values[i]
        return (h,e,m,-w,-z,-abs(grid[i][2]-base[2]),-i)
    winner=max(options,key=quality)
    result=apply(sub,scores,grid[winner])
    assert tuple(result[k] for k in "HWZME")==tuple(values[winner])
    return grid[winner]
def trace_missed(j,trace):
    records=[]
    for r in J:
        q=r['key']
        if not r['targets']:continue
        top=max(r['targets'],key=lambda k:j[q][k])
        neg=max(v for k,v in j[q].items() if k not in r['targets'])
        win=j[q][top]>neg
        hit=bool(set(r['targets'])&set(trace[q]['full'][:5]))
        if win==hit:continue
        d=next(v for v in r['docs'] if v['key']==top)
        eligible=top in r['base'] or r['ask'] and d['addable']
        p=rule.probability(j[q][top],d['words'],d['rank']==0)
        reason=('hit_without_win' if hit else 'ineligible' if not eligible else
                'pointer' if top in trace[q]['pointers'] else 'below_cut' if p<.2 else 'tail')
        records.append(dict(key=q,target=top,reason=reason,strict=j[q][top],margin=j[q][top]-neg,
                            p=p,closest=d['rank']==0,words=d['words'],body=len(trace[q]['full'])))
    return records
def evaluate(arm):
    j,s=arm['jdev'],arm['sdev']
    trace={}
    init=replay(J,j,trace=trace)
    mat=matrix(J,j)
    assert tuple(init[k] for k in 'HWZME')==tuple(mat[:,0].sum(0))
    f=np.array(list(map(fold,J)))
    val=Counter()
    cs=[]
    for i in range(5):
        cfg=fit(mat,J,j,f!=i)
        cs.append(cfg)
        rows=[r for r in J if fold(r)==i]
        val.update(apply(rows,j,cfg))
    cf=fit(mat,J,j,f>=0)
    loss=math.fsum(math.log1p(math.exp((1-2*y)*arm["internal"][k])) for k,y in a.old.items())/len(a.old)
    return dict(loss=loss,wins=a.ranking(J,j)["wins"],default=init,default_s=replay(S,s),cv=dict(val),
                folds=cs,fit=cf,threshold=cut(cf[2]),same=apply(J,j,cf),transfer=apply(S,s,cf),miss=trace_missed(j,trace))
def main():
    out={}
    for name,arm in arms():
        rec=out[name]=evaluate(arm)
        print(name,round(rec['loss'],6),rec['wins'],*[','.join(str(rec[k][z]) for z in "HWZME") for k in ("default","cv","same","default_s","transfer")],rec['fit'],flush=True)
    assert out['live']['default']['H']==119 and out['2b-last']['wins']==129
    (here/'calibration.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
    for name in ['2b-last','2b-last-w8']:
        rows=out[name]['miss']
        print(name,Counter(r['reason'] for r in rows))
        with (here/(name+'-diff.csv')).open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
if __name__=='__main__':main()
