from pathlib import Path
import json,sys,math,csv,statistics
here=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def summarize(tag):
    out={}
    for code in ['semantic','two-hop']:
        p=here/tag/(code+'.json')
        if not p.is_file():continue
        rec=read(p)
        qs=read(here.parents[1]/'benchmarks'/('synthetic-'+code+'.json'))['queries']
        for source,rows in rec['data'].items():
            v=dict(hit=0,multi=0,exact=0,wrong=0,disturbed=0,pointer_wrong=0,ran=0,degraded=0,n=len(qs))
            times=[]
            for q,r in zip(qs,rows,strict=True):
                assert q['id']==r['qid']
                t=set(q['targets'])
                b=set(r['shown'])
                f=set(r['shown'][:5])
                v['hit']+=bool(t&f)
                v['multi']+=len(t)>1 and t<=f
                v['wrong']+=len(b-t)
                v['exact']+=t<=f and b<=t
                v['disturbed']+=not t and bool(b)
                v['pointer_wrong']+=len(set(r['ptr'])-t)
                v['ran']+=r['stage']=='ran'
                v['degraded']+=bool(r['degraded'])
                times.append(r['ms'])
            v['p50']=round(statistics.median(times))
            v['p95']=round(sorted(times)[math.ceil(len(times)*.95)-1])
            out[code+'/'+source]=v
            print(tag,code,source,v)
    path=here/(tag+'.memory.csv')
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        out['peak']={k:round(max(int(row[k]) for row in rows)/2**20,1) for k in ['dedicated','shared']}
        print(len(rows),out['peak'])
    return out
if __name__=='__main__':
    for tag in sys.argv[1:]:summarize(tag)
