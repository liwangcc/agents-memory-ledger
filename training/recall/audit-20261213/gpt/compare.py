"""Rebuild the audit from frozen reviews. Does not run inference or edit sources."""
import json, sys
from collections import Counter, defaultdict
from blind import HERE, ROOT, SOURCE, MANIFEST, LIBS, name, sha, read, save, sources, vote, mask, parse, progress
from adjudication import reasons, direct, constraint, role, tags

def dump(filename,records):
    data=''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in records)
    (HERE/filename).write_bytes(data.encode())

def lang(n):
    return 'zh' if n<20 else 'en' if n<=26 else {27:'ru',28:'de',29:'ja'}[n]

def load():
    inv=read(HERE/'inventory.json')
    assert sha(MANIFEST)==inv['manifest_sha256']
    assert sha(ROOT/'training/train.py')==read(MANIFEST)['script_sha256']
    info=sources()
    fr=read(HERE/'frozen.json')
    p=HERE/'independent.jsonl'
    assert (HERE/'independent.sha256').read_text().split()==[sha(p),p.name]
    judgments=list(map(json.loads,p.read_bytes().splitlines()))
    assert judgments==[d for n in LIBS for d in parse(n,read(vote(n)))]
    assert len(judgments)==len({(d['library'],d['message_index']) for d in judgments})==971
    assert set(fr)==set(map(name,LIBS))
    byq={(r['library'],r['message_index']):r for r in judgments}
    questions=[]; pairs=[]; out=[]; facts={}; seen=set(); old_yes=set()
    for n,spec in zip(LIBS,inv['training'],strict=True):
        l=name(n); source=SOURCE/(l+'.json')
        assert spec['library']==l and sha(source)==spec['source_sha256']==info[l]['sha256']
        assert sha(mask(n))==spec['blind_sha256'] and sha(vote(n))==fr[l]
        x=read(source); card=read(mask(n))
        assert card['facts']==x['facts'] and card['questions']==[[i,q] for i,(_,q,_) in enumerate(x['msgs']) if (n,i)!=(5,18)]
        F={k:(s,w) for k,s,w in x['facts']}
        assert set(F)=={f'a{i}' for i in range(1,25)}
        for a,(s,w) in F.items():
            facts[(l,a)]=dict(library=l,fact_id=a,language=lang(n),fact=s,keywords=w)
        for i,q in card['questions']:
            k,qq,gold=x['msgs'][i]; d=byq[l,i]; yes=d['yes']; maybe=d['uncertain']
            assert q==qq and len(set(gold))==len(gold) and set(gold)<=F.keys()
            assert not set(yes)&set(maybe) and d['reviewed_count']==24
            base=dict(library=l,message_index=i,kind=k,language=lang(n),query=q)
            changes=[]
            for a,(s,w) in F.items():
                key=(n,i,int(a[1:])); original='YES' if a in gold else 'NO'
                if a in gold:old_yes.add(key)
                review='YES' if a in yes else 'UNCERTAIN' if a in maybe else 'NO'
                assert key not in seen
                seen.add(key)
                status='same'
                if original!=review:
                    reason=reasons.get(key,d['notes'].get(a))
                    assert reason and len(reason)>5,(key,reason)
                    status=('uncertain' if review=='UNCERTAIN' else 'reverse' if review=='NO' else
                        'direct' if key in direct else 'constraint' if key in constraint else 'scope')
                    changes.append(status)
                    out.append(dict(library=l,message_index=i,fact_id=a,query=q,fact=s,original=original,review=review,reason=reason,
                                    kind=k,language=lang(n),keywords=w,evidence=status))
                pairs.append(dict(**base,fact_id=a,fact=s,keywords=w,original=original,review=review,evidence=status,keyword_role=key in role))
            questions.append(dict(**base,original_ids=gold,yes=yes,uncertain=maybe,changes=changes))
    assert len(seen)==len(pairs)==23304 and len(old_yes)==783
    assert role<=old_yes and not (direct & constraint)
    assert len(direct|constraint)==sum(p['evidence'] in ('direct','constraint') for p in pairs)
    assert set(reasons)<={(int(v['library'][4:]),v['message_index'],int(v['fact_id'][1:])) for v in out}
    assert len(out)==len({(r['library'],r['message_index'],r['fact_id']) for r in out})
    return questions,pairs,facts,out

if __name__=='__main__':
    Q,P,F,D=load()
    print(Counter(x['evidence'] for x in D))
    dump('disagreements.jsonl',D)
    dump('questions.jsonl',Q)
    dump('keyword_roles.jsonl',[p for p in P if p['keyword_role']])
    save(HERE/'observations.json',{name(n):read(vote(n))['issues'] for n in LIBS},True)
    print('questions',len(Q),'pairs',len(P),'facts',len(F),'review queue',len(D))
