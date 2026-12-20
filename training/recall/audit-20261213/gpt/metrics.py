"""Descriptive statistics only, after the signed independent review. Stdlib, no inference."""
from compare import *
from itertools import combinations
from statistics import mean, median
import unicodedata

def dist(z):return dict(sorted(Counter(z).items()))
def groups(z,key):
    out=defaultdict(list)
    for x in z:out[x[key]].append(x)
    return out
def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if c.isalnum())
def grams(s,n):
    return {s[i:i+n] for i in range(max(1,len(s)-n+1))} - {''}
def summary(Q,P):
    pos=sum(len(q['original_ids']) for q in Q)
    c=Counter(p['original']+'_'+p['review'] for p in P)
    high={'direct','constraint'}
    plus=high|{'scope'}
    def cnt(labels):return sum(bool(set(q['changes'])&labels) for q in Q)
    oldmulti=[q for q in Q if len(q['original_ids'])>1]
    newmulti=[q for q in Q if len(q['yes'])>1]
    def missing(q):return bool(set(q['yes'])-set(q['original_ids']))
    def subset(q):return set(q['original_ids'])<set(q['yes'])
    assert len(P)==len(Q)*24 and c['YES_YES']+c['YES_NO']+c['YES_UNCERTAIN']==pos
    return dict(questions=len(Q),pairs=len(P),original_yes=pos,original_no=len(P)-pos,
        review_yes=sum(len(q['yes']) for q in Q),review_no=c['NO_NO']+c['YES_NO'],
        matrix={s+'_'+t:c[s+'_'+t] for s in ('YES','NO') for t in ('YES','NO','UNCERTAIN')},
        original_targets=dist(len(q['original_ids']) for q in Q),
        review_targets_excluding_uncertain=dist(len(q['yes']) for q in Q),
        evidence=dist(p['evidence'] for p in P if p['evidence']!='same'),
        questions_any_queue=cnt(plus|{'reverse','uncertain'}),questions_opposite=cnt(plus|{'reverse'}),
        questions_uncertain=cnt({'uncertain'}),questions_added=cnt(plus),
        questions_priority_added=cnt(high),questions_removed=cnt({'reverse'}),
        questions_strict_superset=sum(subset(q) for q in Q),questions_original_multi=len(oldmulti),
        original_multi_with_addition=sum(missing(q) for q in oldmulti),
        original_multi_with_priority_addition=sum(bool(high&set(q['changes'])) for q in oldmulti),
        review_multi=len(newmulti),review_multi_with_addition=sum(missing(q) for q in newmulti),
        single_to_multi=sum(len(q['original_ids'])==1 and len(q['yes'])>1 for q in Q),
        originally_single_with_priority_addition=sum(len(q['original_ids'])==1 and bool(high&set(q['changes'])) for q in Q),
        original_and_added=sum(bool(q['original_ids']) and missing(q) for q in Q),
        original_retained_and_added=sum(bool(set(q['yes'])&set(q['original_ids'])) and missing(q) for q in Q),
        paired_label_excess=sum(max(0,len(q['yes'])-len(q['original_ids'])) for q in Q))

def duplicates(records,field):
    keys=defaultdict(list); units=[];raw=Counter()
    for x in records:
        key=x['library']+'/'+str(x['message_index'] if field=='query' else x['fact_id'])
        val=x[field];raw[val]+=1; v=norm(val)
        keys[v].append(key);units.append((key,v,grams(v,3)))
    examples=[]
    for (i,x,a),(j,y,b) in combinations(units,2):
        if x==y or min(len(a),len(b))<.70*max(len(a),len(b)):continue
        sim=len(a&b)/len(a|b)
        if sim>=.70:examples.append([i,j,round(sim,5)])
    return dict(records=len(records),raw_unique=len(raw),normalized_unique=len(keys),
        exact_groups=[v for v in keys.values() if len(v)>1],
        near_pairs_excluding_exact=sorted(examples,key=lambda t:-t[2]))

def describe(z):
    z=sorted(z)
    return dict(n=len(z),mean=round(mean(z),2),median=median(z),min=z[0],max=z[-1])
def feature_stats(P):
    def small(arr):
        return dict(n=len(arr),old_yes=sum(x['original']=='YES' for x in arr),
                    old_no=sum(x['original']=='NO' for x in arr),
                    added=sum(x['evidence'] in ('direct','constraint','scope') for x in arr),
                    priority_added=sum(x['evidence'] in ('direct','constraint') for x in arr))
    flags=defaultdict(list)
    for p in P:
        q=norm(p['query']);s=norm(p['fact'])
        match=any(len(norm(k))>=2 and norm(k) in q for k in p['keywords'])
        common=bool(grams(q,2)&grams(s,2))
        flags[('tag' if match else 'no_tag')+'_'+('body' if common else 'no_body')].append(p)
    return {k:small(v) for k,v in sorted(flags.items())}
def coverage(F,P):
    a=Counter((p['library'],p['fact_id']) for p in P if p['original']=='YES')
    b=Counter((p['library'],p['fact_id']) for p in P if p['review']=='YES')
    inv=[dict(library=l,fact_id=k,original_count=a[l,k],review_count=b[l,k],
              old_no_to_yes=sum(p['original']=='NO' and p['review']=='YES' for p in g))
         for (l,k),g in group_facts(P).items()]
    dump('fact_coverage.jsonl',inv)
    assert len(inv)==len(F)
    return dict(total=len(F),original_yes_hist=dist(a[k] for k in F),review_yes_hist=dist(b[k] for k in F),
                unused_now_positive=sum(not a[k] and bool(b[k]) for k in F),
                pairs_added_from_unused=sum(x['old_no_to_yes'] for x in inv if not x['original_count']),
                keyword_counts=dist(len(f['keywords']) for f in F.values()))
def group_facts(P):
    g=defaultdict(list)
    for p in P:g[p['library'],p['fact_id']].append(p)
    return g

def templates(Q,F):
    kindbyidx={i:sorted({q['kind'] for q in Q if q['message_index']==i}) for i in range(36)}
    assert all(len(v)==1 for v in kindbyidx.values())
    old={ (q['library'],q['message_index']):set(q['original_ids']) for q in Q }
    neighbors={}
    for a,b in combinations([1,21,27,29],2):
        neighbors[f'{a}-{b}']=[sum(old[name(a),i]==old[name(b),i] for i in range(24)),24]
    for a,b in combinations([5,22,28],2):
        idx=[i for i in range(24) if (name(a),i) in old and (name(b),i) in old]
        neighbors[f'{a}-{b}']=[sum(old[name(a),i]==old[name(b),i] for i in idx),len(idx)]
    bylang={}
    for lang_id,g in groups(Q,'language').items():
        v=[q for q in g if q['kind']=='t']
        bylang[lang_id]=dict(questions=len(g),tasks=len(v),
            queries_containing_bang=sum('!' in unicodedata.normalize('NFKC',q['query']) for q in g))
    phrases={}
    for marker in ['帮我','分别','谢谢','嘿','哈哈','thanks','hey','write','set up','who']:
        z=[q for q in Q if marker in q['query'].casefold()]
        phrases[marker]=dict(n=len(z),kind=dist(q['kind'] for q in z),
            any_target=sum(bool(q['original_ids']) for q in z),multi=sum(len(q['original_ids'])>1 for q in z))
    return dict(index_kind={i:v[0] for i,v in kindbyidx.items()},
        same_original_fact_slots_on_indices_0_23=neighbors,language=bylang,substring_examples=phrases)
