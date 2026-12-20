"""Prepare label-free cards. Only the scorer after freeze may use historical annotations."""
from pathlib import Path
import hashlib, json, sys, os

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
SOURCE=ROOT.parent/'hermes-optimization/memory/recall-race/finetune/data'
MANIFEST=ROOT/'training/runs/judge-q3r-0.6b-20261213-1/manifest.json'
LIBS=[n for n in range(1,31) if n%10]
name=lambda n:f'lib_{n:02d}'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_bytes())
def save(p,x,replace=False):
    data=(json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode()
    if replace:
        tmp=p.with_suffix('.part')
        tmp.write_bytes(data)
        os.replace(tmp,p)
    elif p.exists():
        assert p.read_bytes()==data, p
    else:
        with p.open('xb') as f: f.write(data)
def mask(n): return HERE/'blind'/f'{name(n)}.json'
def vote(n): return HERE/'votes'/f'{name(n)}.json'
def progress(status):
    done=[n for n in LIBS if vote(n).exists()]
    k=sum(len(read(vote(n))['judgments']) for n in done)
    save(HERE/'progress.json',dict(status=status,completed=list(map(name,done)),
         pending=[name(n) for n in LIBS if n not in done],questions=k,total_questions=971,
         pairs=k*24,total_pairs=23304,coverage=k/971),True)
def sources():
    meta=read(MANIFEST)['data']
    records={Path(x['path']).stem:x for x in meta['files'] if Path(x['path']).stem.startswith('lib_')}
    assert sorted(records)==[name(i) for i in range(1,31)]
    assert set(meta['exclusions']['pair_ids'])=={f'lib_05/18/a{i}' for i in range(1,25)}
    for i in range(1,31):
        rec=records[name(i)]
        assert sha(SOURCE/(name(i)+'.json'))==rec['sha256']
        assert rec['split']==('train' if i%10 else 'dev')
    return records
def prepare():
    records=sources()
    for d in ('blind','votes'): (HERE/d).mkdir(exist_ok=True)
    inventory=[]
    for n in LIBS:
        obj=read(SOURCE/f'{name(n)}.json')
        assert len(obj['msgs'])==36 and len(obj['facts'])==24
        assert {f[0] for f in obj['facts']}=={f'a{i}' for i in range(1,25)}
        questions=[[i,m[1]] for i,m in enumerate(obj['msgs']) if (n,i)!=(5,18)]
        assert all(q and isinstance(q,str) for _,q in questions)
        save(mask(n),dict(library=name(n),facts=obj['facts'],questions=questions))
        inventory.append(dict(library=name(n),source_sha256=records[name(n)]['sha256'],
                         blind_sha256=sha(mask(n)),questions=len(questions)))
    assert sum(i['questions'] for i in inventory)==971
    save(HERE/'inventory.json',dict(manifest_sha256=sha(MANIFEST),verified_file_hashes=30,
         training=inventory,excluded=['lib_10','lib_20','lib_30','lib_05/18']))
    progress('blind_review')
    print('30 hashes OK. 27 training libraries. 971 questions x 24 facts.')
def show(n):
    x=read(mask(n))
    print(name(n))
    for k,s,w in x['facts']: print(k[1:],s,'|'.join(w))
    for i,q in x['questions']:print(f'{i:02d}',q)
def parse(n,rec):
    x=read(mask(n)); keys={f[0] for f in x['facts']}
    assert rec['blind_sha256']==sha(mask(n))
    ids=[i for i,q in x['questions']]
    assert list(map(int,rec['judgments']))==ids
    result=[]
    for i in ids:
        token=rec['judgments'][str(i)]
        pos=[]; maybe=[]
        if token!='-':
            for part in token.split(','):
                k='a'+part.lstrip('?')
                assert k in keys and k not in pos+maybe,(i,token)
                (maybe if part.startswith('?') else pos).append(k)
        notes={'a'+k.split('/')[1]:v for k,v in rec['notes'].items() if k.startswith(str(i)+'/')}
        assert set(maybe)<=set(notes) and set(notes)<=keys,(n,i,token,notes)
        result.append(dict(library=name(n),message_index=i,yes=pos,uncertain=maybe,reviewed_count=24,notes=notes))
    for key,reason in rec['notes'].items():
        a,b=key.split('/')
        assert int(a) in ids and 'a'+b in keys and reason, key
    return result
def record(n):
    assert not (HERE/'independent.jsonl').exists()
    entry=json.load(sys.stdin)
    ids=[i for i,q in read(mask(n))['questions']]
    tokens=entry.pop('tokens').split()
    assert len(tokens)==len(ids),(n,len(tokens),len(ids),list(zip(ids,tokens)))
    entry.update(blind_sha256=sha(mask(n)),judgments={str(i):t for i,t in zip(ids,tokens,strict=True)})
    answers=parse(n,entry)
    save(vote(n),entry)
    progress('blind_review')
    print(name(n),'saved',len(answers),'questions. Reviewed pairs:',read(HERE/'progress.json')['pairs'])
def freeze():
    assert not (HERE/'independent.jsonl').exists()
    assert sha(MANIFEST)==read(HERE/'inventory.json')['manifest_sha256']
    rows=[d for n in LIBS for d in parse(n,read(vote(n)))]
    assert len(rows)==len({(d['library'],d['message_index']) for d in rows})==971
    stream=b''.join((json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n').encode() for d in rows)
    p=HERE/'independent.jsonl'
    with p.open('xb') as f:f.write(stream)
    with (HERE/'independent.sha256').open('x',encoding='utf-8') as f:print(sha(p),p.name,sep='  ',file=f)
    save(HERE/'frozen.json',{name(n):sha(vote(n)) for n in LIBS})
    progress('frozen_pending_comparison')
    print(sha(p))
if __name__=='__main__':
    cmd,*args=sys.argv[1:]
    if cmd=='prepare':prepare()
    if cmd=='show':show(int(args[0]))
    if cmd=='record':record(int(args[0]))
    if cmd=='freeze':freeze()
