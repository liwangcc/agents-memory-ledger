"""Deterministic three-way reconciliation. Python 3.11+ stdlib. No inference or relabeling."""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import json, hashlib, unicodedata, sys

HERE=Path(__file__).resolve().parent
AUDIT=HERE.parent
ROOT=HERE.parents[3]
MANIFEST=ROOT/'training/runs/judge-q3r-0.6b-20261213-1/manifest.json'
SOURCE=ROOT.parent/'hermes-optimization/memory/recall-race/finetune/data'
FROZEN={
 'gpt':'6af5938a5ca70c2c1be4975ac5275a6c24978ab884d315d49d33fa659b139208',
 'claude':'469c4dbe918aaeca7a6dcb2d2cb01524a2cbd30d10aa23b550c554a83cc87bae',
 'gemini':'6d59b63b5ddd2e512a229cec3a1d121702f1d518ce575759c46a1d3d272817c7'}
WHO=list(FROZEN)
def read(p):return json.loads(p.read_bytes())
def lines(p):return list(map(json.loads,p.read_bytes().splitlines()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def encode(d):return json.dumps(d,ensure_ascii=False,separators=(',',':'))
def output(file,body):
    p=HERE/file;data=body.encode('utf8')
    if '--check' in sys.argv:assert p.read_bytes()==data,file
    else:p.write_bytes(data)
def save(file,x):output(file,json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def stream(file,z):output(file,''.join(encode(x)+'\n' for x in z))
def unique(z,key):
    r={key(t):t for t in z}
    assert len(z)==len(r)
    return r
def key(d):return (d['library'],d['message_index'])
def tag(p):return '/'.join(map(str,p))
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if c.isalnum())
def corpus():
    m=read(MANIFEST)['data']
    C=unique(read(AUDIT/'claude/sha256-check.json')['files'],lambda t:t['library'])
    G=read(AUDIT/'gemini/sha256_verification.json')['files']
    inv=read(AUDIT/'gpt/inventory.json')
    A=unique(inv['training'],lambda t:t['library'])
    assert sha(MANIFEST)==inv['manifest_sha256']==read(AUDIT/'claude/sha256-check.json')['manifest_sha256']
    assert set(m['exclusions']['pair_ids'])=={f'lib_05/18/a{n}' for n in range(1,25)}
    records={Path(x['path']).stem:x for x in m['files'] if Path(x['path']).stem.startswith('lib_')}
    assert len(records)==len(C)==len(G)==30 and len(A)==27
    Q={}; verified={}
    for n in range(1,31):
        l=f'lib_{n:02d}';f=l+'.json';p=SOURCE/f
        digest=sha(p)
        assert digest==C[l]['sha256']==records[l]['sha256']==G[f]['actual']==G[f]['expected']
        assert records[l]['split']==C[l]['split']==('train' if n%10 else 'dev')
        verified[l]=digest
        if n%10==0:continue
        assert A[l]['source_sha256']==digest
        x=read(p);assert len(x['msgs'])==36
        facts={a:(s,w) for a,s,w in x['facts']}
        assert len(x['facts'])==24 and set(facts)=={f'a{j}' for j in range(1,25)}
        lang='zh' if n<20 else 'en' if n<27 else {27:'ru',28:'de',29:'ja'}[n]
        for i,(k,q,targets) in enumerate(x['msgs']):
            if (n,i)==(5,18):continue
            assert len(set(targets))==len(targets) and set(targets)<=facts.keys()
            Q[l,i]=dict(kind=k,language=lang,query=q,targets=targets,facts=facts)
    assert len(Q)==971 and sum(len(t['targets']) for t in Q.values())==783
    return Q,verified

def join():
    Q,verified=corpus()
    V={};D={};checks={}
    for w in WHO:
        base=AUDIT/w
        p=base/'independent.jsonl';digest=sha(p)
        assert digest==FROZEN[w]==(base/'independent.sha256').read_text(encoding='utf-8-sig').split()[0]
        V[w]=unique(lines(p),key)
        assert V[w].keys()==Q.keys()
        for k,v in V[w].items():
            ids=v['yes']+v['uncertain']
            assert v['reviewed_count']==24 and len(ids)==len(set(ids)) and set(ids)<=Q[k]['facts'].keys()
        D[w]=unique(lines(base/'disagreements.jsonl'),lambda x:(*key(x),x['fact_id']))
        checks[w]={s:sha(base/s) for s in ('independent.jsonl','independent.sha256','disagreements.jsonl','statistics.json','report.md')}
    adjud=read(AUDIT/'claude/adjudication.json')
    P=[];review=[];questions=[]
    for (l,i),q in Q.items():
        qp=[];data=dict(library=l,message_index=i,kind=q['kind'],language=q['language'])
        for a,(s,kw) in q['facts'].items():
            idx=(l,i,a);pid=tag(idx)
            orig='YES' if a in q['targets'] else 'NO'
            votes={};why={}
            for w in WHO:
                v=V[w][l,i]
                label='YES' if a in v['yes'] else 'UNCERTAIN' if a in v['uncertain'] else 'NO'
                votes[w]=label
                if label==orig:
                    assert idx not in D[w],(w,pid)
                else:
                    d=D[w].pop(idx)
                    assert (d['original'],d['review'],d['query'],d['fact'])==(orig,label,q['query'],s),(w,pid)
                    assert d['reason'].strip()
                    why[w]=d['reason']
            flip='NO' if orig=='YES' else 'YES'
            cc=Counter(votes.values());diff=cc[flip];unc=cc['UNCERTAIN']
            bucket=('unanimous_flip' if diff==3 else 'two_flip_one_uncertain' if diff==2 and unc else
                'two_flip_one_original' if diff==2 else 'one_flip' if diff==1 else
                'all_uncertain' if unc==3 else 'uncertain_only' if unc else 'unchanged')
            j=dict(**data,fact_id=a,pair_id=pid,original=orig,votes=votes,reverse_votes=diff,uncertain_votes=unc,bucket=bucket,
                keyword_match=any(len(norm(k))>=2 and norm(k) in norm(q['query']) for k in kw))
            qp.append(j);P.append(j)
            if why:
                review.append(dict(**j,query=q['query'],fact=s,keywords=kw,original_targets=q['targets'],reasons=why,
                    claude_after_unblinding=adjud.get(pid)))
        questions.append(dict(**data,query=q['query'],original=q['targets'],
             **{w:{k:V[w][l,i][k] for k in ('yes','uncertain')} for w in WHO},
             unanimous_add=[p['fact_id'] for p in qp if p['reverse_votes']==3 and p['original']=='NO'],
             unanimous_remove=[p['fact_id'] for p in qp if p['reverse_votes']==3 and p['original']=='YES'],
             two_add=[p['fact_id'] for p in qp if p['reverse_votes']==2 and p['original']=='NO'],
             all_uncertain=[p['fact_id'] for p in qp if p['uncertain_votes']==3],
             any_flag=any(p['bucket']!='unchanged' for p in qp)))
    assert not any(D.values()) and len(P)==len({p['pair_id'] for p in P})==23304
    for w in WHO:
        c=Counter((p['original'],p['votes'][w]) for p in P)
        reported=read(AUDIT/w/'statistics.json')
        for (o,r),n in c.items():
            if w=='gpt':v=reported['total']['matrix'][o+'_'+r]
            elif w=='claude':v=reported['review']['confusion'][f'original_{o}_review_{r}']
            else:v=reported['overall_confusion'][f'orig_{o}__rev_{r}']
            assert v==n,(w,o,r,v,n)
    return P,review,questions,dict(manifest_sha256=sha(MANIFEST),historical_hashes=verified,inputs=checks,
          claude_post_review_sha256=sha(AUDIT/'claude/adjudication.json'),verified_question_keys=971,verified_pair_keys=23304,
          validated_disagreement_records=sum(len(d['reasons']) for d in review))

def summarize(P,Q):
    def count(rows):
        return dict(pairs=len(rows),questions=len({key(p) for p in rows}),facts=len({(p['library'],p['fact_id']) for p in rows}),
            libraries=len({p['library'] for p in rows}),without_keyword=sum(not p['keyword_match'] for p in rows))
    def subsets(old):
        return {str(k):count([p for p in P if p['original']==old and p['reverse_votes']>=k]) for k in [1,2,3]}
    def hist(items):return dict(sorted(Counter(items).items()))
    def qdelta(q,k):
        return len(q['original'])+len(q['unanimous_add'])-len(q['unanimous_remove'])+(len(q['two_add']) if k==2 else 0)
    def retained(q):
        return bool(set(q['original']).intersection(*(q[w]['yes'] for w in WHO)))
    flagged=[p for p in P if p['bucket']!='unchanged']
    return dict(questions=len(Q),pairs=len(P),old_yes=count([p for p in P if p['original']=='YES']),
        old_no=count([p for p in P if p['original']=='NO']),
        any_flag=count(flagged),buckets={k:count([p for p in flagged if p['bucket']==k]) for k in sorted({p['bucket'] for p in flagged})},
        per_auditor={w:dict(matrix=hist(p['original']+'_'+p['votes'][w] for p in P),
            selected_per_message=hist(len(q[w]['yes']) for q in Q),
            messages_with_multiple_yes=sum(len(q[w]['yes'])>=2 for q in Q)) for w in WHO},
        original_per_message=hist(len(q['original']) for q in Q),
        original_multi=sum(len(q['original'])>=2 for q in Q),
        additions_at_least=subsets('NO'),removals_at_least=subsets('YES'),
        added_questions_also_retaining_shared_original={str(k):sum(retained(q) for q in Q if q['unanimous_add'] or (k==2 and q['two_add'])) for k in (2,3)},
        unchanged_unanimous=hist(p['original'] for p in P if p['bucket']=='unchanged'),
        full_vote_patterns=hist(p['original']+'_'+''.join(v[0] for v in p['votes'].values()) for p in P),
        changes_at_least={str(k):count([p for p in P if p['reverse_votes']>=k]) for k in (1,2,3)},
        sensitivity_if_only_flips_applied={str(k):dict(multi=sum(qdelta(q,k)>=2 for q in Q),
            targets=sum(qdelta(q,k) for q in Q),hist=hist(qdelta(q,k) for q in Q)) for k in (2,3)},
        all_uncertain_by_original=hist(p['original'] for p in P if p['uncertain_votes']==3),
        direct_yes_no_split=count([p for p in P if {'YES','NO'}<=set(p['votes'].values())]))

def main():
    assert __debug__
    P,D,Q,Z=join()
    assert not any(p['reverse_votes']==2 and p['original']=='YES' for p in P)
    stats=dict(total=summarize(P,Q),order=WHO,
         vote_key='ORIGINAL followed by initials Y/N/U for gpt, claude, gemini; uncertain is a separate vote',
         keyword_rule='NFKC, casefold and keep alphanumerics. Query contains a complete normalized keyword (length >= 2).',
         sensitivity='Hypothetical only. Retain all other original labels including uncertain; no changes written to training data.')
    for field in ('kind','language','library'):
        stats['by_'+field]={v:summarize([p for p in P if p[field]==v],[q for q in Q if q[field]==v]) for v in sorted({q[field] for q in Q})}
    stats['pairs_of_auditors']={}
    for a,b in combinations(WHO,2):
        v=Counter(p['votes'][a]+'_'+p['votes'][b] for p in P)
        stats['pairs_of_auditors'][a+'_'+b]=dict(matrix=dict(v),opposite=v['NO_YES']+v['YES_NO'],
            shared_additions=sum(p['original']=='NO' and p['votes'][a]==p['votes'][b]=='YES' for p in P),
            shared_removals=sum(p['original']=='YES' and p['votes'][a]==p['votes'][b]=='NO' for p in P))
    clear=[d for d in D if (d['claude_after_unblinding'] or {}).get('verdict','').endswith('·明确')]
    stats['claude_clear_after_unblinding']=[d['pair_id'] for d in clear]
    assert len(clear)==13 and all(d['reverse_votes']==3 for d in clear)
    assert len(D)==329 and len(Q)==971 and Z['validated_disagreement_records']==650
    assert sum(1 for q in Q if q['any_flag'])==len({key(d) for d in D})
    assert sum(len(q['unanimous_add']) for q in Q)==32 and sum(len(q['unanimous_remove']) for q in Q)==3
    save('verification.json',Z);save('statistics.json',stats)
    stream('all_votes.jsonl',P);stream('questions.jsonl',Q);stream('disagreements.jsonl',D)
    stream('unanimous.jsonl',[d for d in D if d['reverse_votes']==3])
    stream('two_votes.jsonl',[d for d in D if d['reverse_votes']==2])
    stream('all_uncertain.jsonl',[d for d in D if d['uncertain_votes']==3])
    from render import render
    for filename,body in render(Q,D).items():output(filename,body)
    print('PASS: 30 source hashes, 3 frozen hashes, 971 x 24 x 3 votes, 650 reasons, 329 unique flags, 35 unanimous reversals.')
if __name__=='__main__':main()
