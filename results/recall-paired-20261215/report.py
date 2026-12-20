"""Recompute metrics at unchanged thresholds. All inputs are local development artifacts."""
from collections import Counter
from pathlib import Path
import csv
import json
import math
import sys

from candidate import HERE, ASSETS, SRC, sha, read, checked
from collect import TAGS
from safetensors import safe_open

PRIOR = HERE.parent/'recall-depth-20261215'
FULL = HERE.parent/'recall-full-20261215'
BENCH = HERE.parent/'midpoint-validation-20261214'
sys.path[:0] = [str(PRIOR), str(FULL)]
import calibrate as c
import http_summary
http_summary.here = HERE

PLAN = read(HERE/'plan.json')
DATA = '8156eaa04e9d068cd06cbb0891d55037bbdf57f48e99d5a90b8f125bc07e49de'
EXT = '7bae0238ddf1385f854aba3c03a3cd8a321998cd6348e21ee00a5b52f3224e3e'


def check_train(name, partial, schedules):
    folder = HERE/name
    lock = read(folder/'lock.json')
    assert lock['name']==name and lock['train']==PLAN['train']
    assert lock['script']==sha(HERE/'train24.py') and lock['plan']==sha(HERE/'plan.json')
    assert lock['weight']==read(PRIOR/name/'lock.json')['prefix']['weight']
    assert PLAN['optimizer']=='fused AdamW' and lock['optimizer']=='AdamW'
    for key in ('lr', 'seed', 'batch', 'rank', 'alpha', 'layers', 'epochs', 'words', 'weight_decay'):
        assert lock[key]==PLAN[key], key
    assert lock['precision']=='BF16' and lock['micro']==16 and PLAN['gpu'][name] in lock['gpu']
    assert lock['parameters']=={'08':5308416, '2b':9437184}[name]
    if name=='2b':
        previous=read(FULL/'2b/lock.json')
        assert {k for k in previous if previous[k]!=lock[k]}=={'script','plan','lr'}
        assert previous['lr']==2*lock['lr']
    assert len(lock['probe_norms'])==72 and all(0<n<math.inf for n in lock['probe_norms'])
    keys = {f'model.layers.{i}.mlp.{p}.lora_{l}.weight'
            for i in range(24) for p in PLAN['projections'] for l in 'AB'}
    assert set(lock['modules'])==keys
    results = {}
    for index, tag in enumerate(TAGS, 1):
        receipt = folder/f'{tag}.json'
        if partial and not receipt.exists():
            continue
        info = read(receipt)
        path = receipt.with_suffix('.safetensors')
        assert info['lock']==sha(folder/'lock.json')
        if name=='2b' and not partial:
            assert read(folder/'remote-sha256.json')[path.name]==info['sha256']
        assert info['epoch']==index/2 and info['steps']==(915 if index%2 else 1830)
        batches=schedules[(index-1)//2][:info['steps']]
        assert info['n']==sum(map(len,batches)) and math.isfinite(info['loss'])
        assert sha(path)==info['sha256']
        with safe_open(str(path), framework='numpy') as f:
            assert set(f.keys())==keys and all(f.get_slice(k).get_dtype()=='F32' for k in keys)
            assert sum(math.prod(f.get_slice(k).get_shape()) for k in keys)==lock['parameters']
        results[tag]=info
    return results


def dev(arm):
    trace = {}
    j = c.replay(c.J, arm['jdev'], trace=trace)
    s = c.replay(c.S, arm['sdev'], trace=trace)
    ce = math.fsum(math.log1p(math.exp((1-2*y)*arm['internal'][k]))
                   for k,y in c.a.old.items()) / len(c.a.old)
    gates = PLAN['gates']
    limits = dict(loss=ce<=gates['old_ce'], j=j['W']<=gates['j_noise'],
                  s=s['W']<=gates['s_noise'], empty=j['Z']<=gates['j_empty_reference'])
    return dict(loss=ce, j=j, s=s, wins=c.a.ranking(c.J, arm['jdev'])['wins'], limits=limits), trace


def paired(a, b):
    result = {}
    for split,rows in [('j',c.J), ('s',c.S)]:
        cnt=Counter()
        for row in rows:
            ref, test = a[row['key']], b[row['key']]
            t=set(row['targets'])
            left,right=ref['full'],test['full']
            hits=[bool(t.intersection(ids[:5])) for ids in [left,right]]
            multi=[len(t)>1 and t.issubset(ids[:5]) for ids in [left,right]]
            exact=[t.issubset(ids[:5]) and not (set(ids)-t-set(row.get('ok',[]))) for ids in [left,right]]
            cnt.update(n=1, body_changed=set(left)!=set(right), ordered_changed=left!=right,
                       pointer_changed=ref['pointers']!=test['pointers'],
                       multi_gain=multi[1] and not multi[0], multi_lost=multi[0] and not multi[1],
                       exact_gain=exact[1] and not exact[0], exact_lost=exact[0] and not exact[1],
                       gain=hits[1] and not hits[0], lost=hits[0] and not hits[1])
        result[split]=dict(cnt)
    return result


def external(rec):
    assert rec['input']==EXT and rec['epoch']==2
    assert sha(BENCH/'independent.csv')==read(PRIOR/'plan.json')['external_labels']
    assert sha(BENCH/'candidates.json')==read(BENCH/'lock.json')['candidates']
    with (BENCH/'independent.csv').open(encoding='utf-8-sig') as f:
        labels = list(csv.DictReader(f))
    counter=Counter()
    for q, doc, result in zip(labels, read(BENCH/'candidates.json'), rec['rows'], strict=True):
        assert q['id']==doc['id']==result['id']
        scores=result['gap']
        assert len(doc['refs'])==len(scores)==20 and all(map(math.isfinite,scores))
        gold=set(q['gold'].split())
        order=sorted(range(20),key=scores.__getitem__,reverse=True)
        top=[doc['refs'][i] for i in order[:5]]
        counter.update(n=1, first=top[0] in gold, hit=bool(gold.intersection(top)), full=gold.issubset(top))
    assert counter['n']==398
    return dict(counter)


def service(name):
    tag='deploy-'+name
    metrics=http_summary.summarize(tag)
    assert 'peak' in metrics
    for code in ('semantic','two-hop'):
        data=read(HERE/tag/(code+'.json'))
        assert data['adapter']==sha(checked(name)) and data['model']==name
        assert data['fixture']==sha(BENCH/'fixtures.json')
        base=read(FULL/'baseline'/(code+'.json'))
        metrics[code+'_checks']=dict(load_seconds=data['load_s'], long_prompt_ms=data['stress_ms'],
                                     same_embedding=base['embed']==data['embed'], same_reminder=base['keep']==data['keep'])
        assert set(data['data'])=={'explicit','person'}
        for rows in data['data'].values():
            assert len(rows)==(100 if code=='semantic' else 9)
    return metrics


def build(partial=False):
    for f,h in PLAN['support'].items():
        assert sha(PRIOR/f)==h
    assert sha(ASSETS/'compare-2b-20261214/train.json')==PLAN['train']
    schedules=read(ASSETS/'compare-2b-20261214/train.json')['plans']
    assert sha(ASSETS/'compare-2b-20261214/dev.json')==DATA
    assert sha(ASSETS/'depth-ext-35.json')==EXT
    out=dict(training={}, dev={}, paired={}, external={}, service={})
    traces={}
    def score(key, arm):
        r,traces[key]=dev(arm)
        out['dev'][key]=r
        print(key, round(r['loss'],6), r['wins'], *(r['j'][v] for v in 'HWZM'),
              r['s']['E'], r['s']['W'], all(r['limits'].values()))
    score('live', c.a.archived)
    assert out['dev']['live']['j']['H']==119
    for name in ('08','2b'):
        prior=read(PRIOR/name/'val-16.json')
        assert prior['epochs']['2']==sha(PRIOR/name/'e2.safetensors')
        score(name+'-four', c.decode(prior['scores'][2]))
        out['external'][name+'-four']=external(read(PRIOR/name/'external-16.json'))
        out['training'][name]=check_train(name,partial,schedules)
        for tag, info in out['training'][name].items():
            path=HERE/name/f'val-16-{tag}.json'
            if partial and not path.exists():
                continue
            v=read(path)
            assert v['script']==sha(HERE/'evaluate.py') and v['data']==DATA
            assert v['adapter']==info['sha256'] and v['epoch']==info['epoch'] and v['lock']==info['lock']
            assert v['plan']==sha(HERE/'plan.json') and v['bits']==16 and v['batches']==513
            score(f'{name}-{tag}', c.decode(v['scores']))
        ext=HERE/name/'external-16.json'
        if not partial or ext.exists():
            rec=read(ext)
            assert rec['adapter']==sha(checked(name)) and rec['script']==sha(HERE/'evaluate.py')
            out['external'][name+'-e2']=external(rec)
        if not partial or (HERE/('deploy-'+name)/'two-hop.json').exists():
            out['service'][name]=service(name)
    ref=read(FULL/'2b/val-16-e2.json')
    assert ref['adapter']==sha(FULL/'2b/e2.safetensors')
    score('2b-previous', c.decode(ref['scores']))
    out['external']['2b-previous']=external(read(FULL/'2b/external-16.json'))
    for depth, label, path in [(4,'win-four',PRIOR), (24,'win-previous',FULL)]:
        previous=read(FULL/f'windows-{depth}-e2.json')
        ext=read(FULL/f'ext-windows-{depth}.json')
        assert previous['adapter']==ext['adapter']==sha(path/'2b/e2.safetensors')
        assert previous['profile']=='instinct-2b-int8' and previous['window']==4
        score(label,c.decode(previous['scores']))
        out['external'][label]=external(ext)
    win={}
    for bits in [16,8]:
        path=HERE/f'windows-{bits}.json'
        if partial and not path.exists():
            continue
        v=win[bits]=read(path)
        assert v['adapter']==sha(checked('2b')) and v['data']==DATA and v['epoch']==2
        assert v['packed']==(150 if bits==8 else 0) and v['adapted']==72
        assert v['window']==4 and v['batches']==513 and v['bits']==bits and '4060' in v['gpu']
        for f in (HERE/'windows_eval.py', HERE/'candidate.py', SRC/'managed_server.py', SRC/'instinct.py'):
            assert v['code'][f.name]==sha(f)
        score(f'win-{bits}', c.decode(v['scores']))
    if len(win)==2:
        assert all(win[8][key]==win[16][key] for key in ('versions','gpu','code','adapter','window','data'))
        diffs=[abs(a-b) for a,b in zip(win[8]['scores'],win[16]['scores'],strict=True)]
        out['quantization']=dict(mae=math.fsum(diffs)/len(diffs), maximum=max(diffs),
                                 sign_flips=sum((a>=0)!=(b>=0) for a,b in zip(win[8]['scores'],win[16]['scores'])),
                                 measurements={str(b): {k:win[b][k] for k in ('packed','window','seconds','reserved_mib')}
                                               for b in (8,16)})
    ext=HERE/'windows-ext-8.json'
    if not partial or ext.exists():
        r=read(ext)
        assert r['adapter']==sha(checked('2b')) and r['bits']==8
        out['external']['win-8']=external(r)
    for a,b in [('2b-four','2b-e2'),('08-four','08-e2'),('2b-previous','2b-e2'),
                ('08-e2','2b-e2'), ('win-16','win-8'), ('2b-e2','win-16'),
                ('win-four','win-8'),('win-previous','win-8'),('live','2b-e2'),('live','win-8')]:
        if a in traces and b in traces:
            out['paired'][a+' -> '+b]=paired(traces[a],traces[b])
    return out


def main():
    partial='--partial' in sys.argv
    result=build(partial)
    if partial:
        return
    report=HERE/'report.json'
    if report.exists():
        assert read(report)==result
    else:
        with report.open('x',encoding='utf8') as f:
            json.dump(result,f,indent=2,allow_nan=False)
    manifest=HERE/'sha256.json'
    files={p.relative_to(HERE).as_posix():sha(p) for p in sorted(HERE.rglob('*'))
           if p.is_file() and p!=manifest and p.suffix in {'.py','.sh','.ps1','.json','.safetensors','.csv'}}
    if manifest.exists():
        assert read(manifest)==files
    elif '--seal' in sys.argv:
        with manifest.open('x',encoding='utf8') as f:
            json.dump(files,f,indent=2)
    print('Verified',len(files),'files, 12 adapters, 14 dev runs, 3 evidence runs and 436 service requests.')


if __name__=='__main__':
    main()
