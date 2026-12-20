"""Compare compact serving probes to the original full-batch scoring pass."""
import csv
from calibrate import decode,here,x,json,J,S,replay,np
def main():
    report={}
    for p in sorted(here.glob('*memory-*.json')):
        v=x.load(p)
        assert v['adapter']==x.file_sha(here/'2b/e2.safetensors')
        if 'parent' in v:assert v['parent']==x.file_sha(here/'footprint.py') and v['script']==x.file_sha(here/'profile_all.py')
        else:assert v['script']==x.file_sha(here/'footprint.py')
        ref=decode(x.load(here/'2b'/f"val-{v['bits']}.json")["scores"][2])
        samples={r["i"]:r['gaps'] for r in v['rows']}
        diff=[]
        rec={k:v[k] for k in ['gpu','bits','window','queries','stress_512','judge_ms','embedding_ms','reminder_diff','keep_ms']}
        for label,rows,offset in [('jdev',J,0),('sdev',S,len(J))]:
            vals={}
            filtered=[]
            for n,r in enumerate(rows,offset):
                if n not in samples and r['docs']:continue
                pred=samples.get(n,[])
                vals[r['key']]=dict(zip([d["key"] for d in r["docs"]],pred,strict=True))
                filtered.append(r)
                for k,value in vals[r['key']].items():diff.append(value-ref[label][r['key']][k])
            orig,new={},{}
            rec[label]=dict(actual=replay(filtered,vals,trace=new),baseline=replay(filtered,ref[label],trace=orig),
                            n=len(filtered),changed=[k for k in new if set(orig[k]['full'])!=set(new[k]['full'])],
                            order=[k for k in new if orig[k]['full']!=new[k]['full']])
        rec["comparison"]=dict(n=len(diff),mae=float(np.abs(diff).mean()),max=float(np.max(np.abs(diff))))
        if p.name.startswith("full-"):assert len(diff)==2807
        if p.with_suffix('.csv').is_file():
            with p.with_suffix('.csv').open(encoding='utf-8-sig') as f:data=list(csv.DictReader(f))
            rec['windows']=dict(samples=len(data),**{k:round(max(int(row[k]) for row in data)/2**20,2) for k in ('dedicated','shared')})
        print(p.name,rec['comparison'],rec.get('windows'),rec['jdev']['actual'],rec['sdev']['actual'],len(rec['jdev']['changed']),len(rec['sdev']['changed']))
        report[p.name]=rec
    (here/'profiles.json').write_text(json.dumps(report,indent=2),encoding='utf8')
if __name__=='__main__':main()
