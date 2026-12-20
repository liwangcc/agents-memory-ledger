"""Read-only verification of sources, frozen votes, per-pair join, summary and queues."""
from metrics import *
from triage import triage

def lines(f):
    return list(map(json.loads,(HERE/f).read_bytes().splitlines()))

def verify():
    assert __debug__, "Do not use python -O"
    assert sha(HERE/'independent.jsonl')=='6af5938a5ca70c2c1be4975ac5275a6c24978ab884d315d49d33fa659b139208'
    Q,P,F,D=load()
    assert lines('disagreements.jsonl')==D and lines('questions.jsonl')==Q
    assert lines('priority.jsonl')==[r for r in D if r['evidence'] in ('constraint','direct','reverse')]
    assert lines('keyword_roles.jsonl')==[p for p in P if p['keyword_role']]
    assert len(lines('keyword_examples.jsonl'))==len(tags)
    assert len(lines('fact_coverage.jsonl'))==648
    assert len({(r['library'],r['message_index'],r['fact_id']) for r in P})==23304
    assert len({p['library'] for p in P})==27
    assert all(p['library'] not in ('lib_10','lib_20','lib_30') and (p['library'],p['message_index'])!=('lib_05',18) for p in P)
    for row in lines('fact_coverage.jsonl'):
        l,a=row['library'],row['fact_id']
        qs=[q for q in Q if q['library']==l]
        assert row['original_count']==sum(a in q['original_ids'] for q in qs)
        assert row['review_count']==sum(a in q['yes'] for q in qs)
        assert row['old_no_to_yes']==sum(a not in q['original_ids'] and a in q['yes'] for q in qs)
    assert all(d['reason'].strip() and d['review']!=d['original'] for d in D)
    stats=read(HERE/'statistics.json')
    for file,digest in stats['sha256'].items():assert sha(HERE/file)==digest
    same=lambda v:json.loads(json.dumps(v))
    assert stats['total']==same(summary(Q,P))
    for key in ('library','kind','language'):
        pp=groups(P,key)
        for k,qs in groups(Q,key).items():
            assert stats['by_'+key][k]==same(summary(qs,pp[k]))
    assert stats['total']['matrix']==dict(YES_YES=769,YES_NO=3,YES_UNCERTAIN=11,NO_YES=125,NO_NO=22274,NO_UNCERTAIN=122)
    assert stats['total']['evidence']==dict(constraint=27,direct=17,reverse=3,scope=81,uncertain=133)
    assert stats['lexical']==feature_stats(P)
    assert stats['template']==same(templates(Q,F))
    assert stats['duplicates']['queries']==duplicates(Q,'query')
    assert stats['duplicates']['facts']==duplicates(list(F.values()),'fact')
    table,md=triage(Q,P,D)
    assert stats['triage']==table and md.encode()==(HERE/'priority.md').read_bytes()
    assert len(D)==261 and len(lines('priority.jsonl'))==47
    report=(HERE/'report.md').read_text(encoding='utf8')
    assert stats['sha256']['independent.jsonl'] in report
    for file in ['statistics.json','priority.md','keyword_roles.jsonl','disagreements.jsonl','questions.jsonl','independent.jsonl']:
        assert ']('+file+')' in report
    state=read(HERE/'progress.json')
    assert len(state['completed'])==27 and state['pending']==[] and state['questions']==971 and state['pairs']==23304 and state['coverage']==1
    if state['status']=='complete':
        for path,digest in state['verified_sha256'].items(): assert sha(HERE/path)==digest,path
    print("PASS: 30 source hashes, training script, frozen reviews, 27 libraries, 971 x 24, 648 facts, 261 rows, 47 priorities, all aggregates checked.")
if __name__=='__main__':verify()
