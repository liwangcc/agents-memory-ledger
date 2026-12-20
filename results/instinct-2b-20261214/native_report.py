"""Paired Windows latency, with consistency checks against offline logs on WSL."""
from full_report import scores,live
from report import a,x,out,delta,file_sha
import json
import numpy as np

def latency(raw):
    v=np.asarray(raw)
    assert np.isfinite(v).all() and v.min()>0
    return dict(n=len(raw),p50=float(np.median(v)),p95=float(np.quantile(v,.95)))

result={}
baseline=x.load(x.out/'win-live.json')
reference=a.read(baseline['logits'])
for name in ('live','8','4'):
    path=out/f'native-{name}.json'
    rec=x.load(path)
    m=rec['meta']
    assert m['script']==file_sha(out/'native.py') and m['kernel']==file_sha(out/'quant.py')
    assert m['text']==x.text_sha and '4060' in m['gpu'] and m['system']=='Windows'
    assert m['bits']==(0 if name=='live' else int(name))
    if name!='live':
        assert m['adapter']==file_sha(out/'pilot/e2.safetensors')
    else:assert m['adapter']==baseline['meta']['adapter']
    assert set(rec['groups'])=={str(i) for i in [*range(65),*range(258,283)]}
    assert set(rec['ms'])=={i for i,g in rec['groups'].items() if g}
    vals={'jdev':{},'sdev':{},'internal':{}}
    times={'jdev':{},'sdev':{}}
    for i,d in rec['groups'].items():
        k,docs,_=x.bundles[int(i)]
        split='jdev' if int(i)<258 else 'sdev'
        vals[split][k]={key:yes-no for key,(no,yes) in zip(docs,d,strict=True)}
        if d:times[split][k]=rec['ms'][i]
    assert all(times[split].keys()==baseline['ms'][split].keys() for split in times)
    if name=='live':base_ms=times
    other=live if name=='live' else scores(x.load(out/f'full-3080-{name}.json')['outputs'][2],False)
    r=result[name]=dict(sha256=file_sha(path),peak_mib=m['peak_mib'],compared_to_wsl=delta(other,vals))
    if name=='live':r['vs_prior_win']=delta(reference,vals)
    for key,t in times.items():
        r[key]=latency(list(t.values()))
        r[key]['times_over_live']=latency([value/base_ms[key][k] for k,value in t.items()])
    print(name,r['jdev'],r['sdev'],r['peak_mib'],[r['compared_to_wsl'][k]['total']['changed_set'] for k in times])
(out/'native-report.json').write_bytes((json.dumps(result,indent=2,allow_nan=False)+'\n').encode())
