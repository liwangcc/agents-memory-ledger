"""Run after blind.py freeze. Reads only the historical training subset and integrity metadata."""
from metrics import *
from triage import triage

def main():
    Q,P,F,D=load()
    dump('disagreements.jsonl',D)
    dump('questions.jsonl',Q)
    dump('keyword_roles.jsonl',[p for p in P if p['keyword_role']])
    save(HERE/'observations.json',{name(n):read(vote(n))['issues'] for n in LIBS},True)
    def split(key):
        pp=groups(P,key)
        return {k:summary(v,pp[k]) for k,v in groups(Q,key).items()}
    def lengths(data,field):
        return {k:describe(len(x[field]) for x in v) for k,v in groups(data,'original').items()}
    def odds(z):
        return {k:describe(len(q['query']) for q in v) for k,v in groups(z,'kind').items()}
    def duplicate_pairs(field):
        pairs=defaultdict(list)
        for p in P:
            key=(norm(p['query']),norm(p['fact']))
            if field=='full':key+=tuple(map(norm,p['keywords']))
            pairs[key].append(p)
        return dict(unique=len(pairs),conflicting_groups=sum(len(set(x['original'] for x in v))>1 for v in pairs.values()))
    key_examples=[]
    for short,issue in tags.items():
        a,b=short.split('/')
        f=F['lib_'+a,'a'+b]
        key_examples.append(dict(**f,review_flag=issue))
    dump('keyword_examples.jsonl',key_examples)
    dump('priority.jsonl',[d for d in D if d['evidence'] in ('direct','constraint','reverse')])
    cross={};lens={};lex={}
    langs=groups(Q,'language')
    for k,v in groups(P,'language').items():
        qk=groups(langs[k],'kind')
        cross[k]={a:summary(qk[a],g) for a,g in groups(v,'kind').items()}
        lens[k]=dict(fact_chars=lengths(v,'fact'),query_chars=lengths(v,'query'),by_kind_query=odds(langs[k]))
        lex[k]=feature_stats(v)
    for q in Q:q['old_size']=min(len(q['original_ids']),2)
    sizes={ (q['library'],q['message_index']):q['old_size'] for q in Q}
    for p in P:p['old_size']=sizes[p['library'],p['message_index']]
    data=dict(sha256={f:sha(HERE/f) for f in ['independent.jsonl','disagreements.jsonl','priority.jsonl','inventory.json','questions.jsonl']},
        methodology=dict(matrix='original_review',old_size='2 means >=2',language='Manual main language of message and fact body by library. Loanwords and terms ignored.',
           word_features='NFKC/casefold/alnum. tag: query contains an entire normalized keyword of length >=2. body: any shared normalized character bigram. Not production words().',
           near='NFKC/casefold/alnum then Jaccard on distinct character trigrams >=0.70, excluding exact matches.',
           lengths='Unicode code points including punctuation. Pair-weighted, except by_kind_query counted once per question.',
           evidence='Post-review triage only. direct and constraint are selected for priority adjudication, not gold labels.'),
        total=summary(Q,P),by_kind=split('kind'),by_original_size=split('old_size'),by_language=split('language'),
        by_library=split('library'),language_by_kind=cross,fact_coverage=coverage(F,P),
        language_pairs={k+'-'+k:len(v)*24 for k,v in langs.items()},cross_language_pairs=0,
        keyword_role_examples=len(role),keyword_other_examples=len(key_examples),
        lengths=lens,lexical=feature_stats(P),lexical_by_language=lex,lexical_by_kind={k:feature_stats(v) for k,v in groups(P,'kind').items()},
        duplicates=dict(queries=duplicates(Q,'query'),facts=duplicates(list(F.values()),'fact'),
                        query_body=duplicate_pairs('body'),query_body_keywords=duplicate_pairs('full')),
        template=templates(Q,F))
    data['triage'],md=triage(Q,P,D)
    (HERE/'priority.md').write_bytes(md.encode())
    assert sum(d['pairs'] for d in data['by_language'].values())==len(P)
    assert sum(data['total']['evidence'].values())==len(D)
    save(HERE/'statistics.json',data,True)
    print(data['total'])
if __name__=='__main__':main()
