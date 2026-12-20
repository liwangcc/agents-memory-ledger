"""Split historical loss by class and account for every target dropped from the live top five."""
import math,csv,json
from full_report import scores,live,a,x,out
from report import file_sha

expected=x.load(out/'full-report.json')
arms={'live':live,'B2-2':a.epoch2}
refs=x.load(out/'report.json')['arms']
for name in ['3080-16','3080-8','3080-4','4060-8']:
    path=out/f'full-{name}.json'
    arms[name]=scores(x.load(path,expected['receipts'][path.name])['outputs'][2],False)
    refs[name]=expected['results'][name]['epochs'][1]['details']
stats={}
base={}
a.stats(x.j,live['jdev'],base)
records=[]
for name,arm in arms.items():
    vals=arm['internal']
    r=stats[name]={}
    for y,cls in [(1,'positive'),(0,'negative')]:
        indices=[k for k,v in a.old.items() if v==y]
        loss=math.fsum(math.log1p(math.exp((1-2*y)*vals[k])) for k in indices)
        r[cls]=dict(count=len(indices),mean=loss/len(indices),contribution=loss/len(a.old),
                    errors=sum((vals[k]>=0)!=bool(y) for k in indices))
    assert abs(r['positive']['contribution']+r['negative']['contribution']-refs[name]['old_loss'])<1e-12
    trace={}
    a.stats(x.j,arm['jdev'],trace)
    changes=[]
    for row in x.j:
        key=row['key']
        targets=set(row['targets'])
        before,after=[set(t[key]['full'][:5])&targets for t in (base,trace)]
        v=arm['jdev'][key]
        for d in sorted(before^after):
            wrong=max(z for doc,z in v.items() if doc not in targets)
            where=('full' if d in after else 'tail' if d in trace[key]['full'] else
                   'pointer' if d in trace[key]['pointers'] else 'absent')
            changes.append(dict(model=name,query=key,target=d,change='lost' if d in before else 'gained',
                live_gap=live['jdev'][key][d],gap=v[d],max_nontarget_gap=wrong,above_all_nontargets=v[d]>wrong,
                where=where,also_lost_by_B2=any(q['key']==key and q['target']==d for q in a.lost)))
    records.extend(changes)
    missed=[q for q in changes if q['change']=='lost']
    r.update(lost=len(missed),gained=len(changes)-len(missed),ranked_above_all=sum(q['above_all_nontargets'] for q in missed),
        pointers=sum(q['where']=='pointer' for q in missed),also_lost_by_B2=sum(q['also_lost_by_B2'] for q in missed))
    assert [r['lost'],r['gained']]==[refs[name]['jdev']['delta_vs_archived'][k] for k in ('lost_item','gained_item')]
    print(name,r['lost'],r['gained'],r['ranked_above_all'],r['pointers'],r['also_lost_by_B2'])
with (out/'target-changes.csv').open('w',encoding='utf8',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
(out/'losses.json').write_bytes((json.dumps(stats,indent=2,allow_nan=False)+'\n').encode())
