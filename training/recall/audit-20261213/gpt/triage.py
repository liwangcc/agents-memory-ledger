"""Readable, self-contained queue for the first discussion. No labels are changed."""
from collections import defaultdict
def triage(Q,P,D):
    byid={(q['library'],q['message_index']):q for q in Q}
    positives=defaultdict(list)
    for q in Q:
        for a in q['original_ids']: positives[q['library'],a].append(q)
    facts={(p['library'],p['fact_id']):p['fact'] for p in P}
    priority=[d for d in D if d['evidence'] in ('direct','constraint','reverse')]
    added=[d for d in D if d['evidence'] in ('direct','constraint')]
    def summarize(rows):
        def others(d):
            return [q for q in positives.get((d['library'],d['fact_id']),[]) if q['message_index']!=d['message_index']]
        return dict(pairs=len(rows),questions=len({(d['library'],d['message_index']) for d in rows}),
               facts=len({(d['library'],d['fact_id']) for d in rows}),libraries=len({d['library'] for d in rows}),
               with_other_original_positive=sum(bool(others(d)) for d in rows),
               with_direct_original_positive=sum(any(q['kind']=='d' for q in others(d)) for d in rows))
    stats={'priority':summarize(priority),'priority_added':summarize(added),
           'all_added':summarize([d for d in D if d['review']=='YES']),
           'task_added':summarize([d for d in D if d['review']=='YES' and d['kind']=='t']),
           'task_priority_added':summarize([d for d in added if d['kind']=='t']),
           'facts_with_direct_and_task_positive':sum({'t','d'}<={q['kind'] for q in g} for g in positives.values())}
    lines=['# 优先对账的 37 题','',
       '这里列出 GPT 冻结判断中的 44 对疑似漏项和 3 对疑似多标。相同题目合并展示。标为“直接证据”的事实也可能与旧答案重复。此表供独立判断完成后讨论，不能直接用于改标。','',
       '每题先看旧标选中的事实是否能答全，再检查新增事实改变了什么。若要额外假设人物、时间或场景，先保留争议。同一事实在其他问题中获选，只说明它曾被用过。','',
       '题号和关联题号均从 0 开始。点号后的 a 编号是库内事实。完整关键词、存疑项及其余分歧见 [disagreements.jsonl](disagreements.jsonl)。','']
    seen=set()
    for d in priority:
        l,i=d['library'],d['message_index']
        if (l,i) in seen:continue
        seen.add((l,i))
        row=byid[l,i]
        ids=lambda arr:'、'.join(arr) or '无'
        lines.extend([f"## {l}/{i}　{row['query']}",'',
            f"原标 **{ids(row['original_ids'])}**　GPT 选中 **{ids(row['yes'])}**　存疑 **{ids(row['uncertain'])}**",''])
        for x in priority:
            if (l,i)!=(x['library'],x['message_index']):continue
            a=x['fact_id'];label={'direct':'直接证据','constraint':'交付约束','reverse':'疑似多标'}[x['evidence']]
            lines.append(f"- **{a} · {label}**　{x['reason']}")
            lines.append('  - 本条原文　'+facts[l,a])
            other=[str(q['message_index'])+' '+q['query'] for q in positives[l,a] if q['message_index']!=i]
            if other:lines.append('  - 同库选中过本条的其他题　'+' ／ '.join(other))
        lines.append('')
    assert len(seen)==stats['priority']['questions']==37
    return stats,'\n'.join(lines)+'\n'
