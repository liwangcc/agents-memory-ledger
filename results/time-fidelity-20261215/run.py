"""One model group through the stations on one question set: write and read back, judge pairs, recall, display.

    python run.py <group> <set.json> <tag> <full dir> <temp dir>

The record with every sentence and block goes to <full dir>/<tag>.json (outside the repository); the repository gets
runs/<tag>.json with ids, scores and outcomes only."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import harness as h
import scoring

SOURCES = ('explicit', 'person')
EXTRA = ('similar', 'possible_conflicts', 'past_versions', 'alike', 'hint')  # what an add may say about lookalikes


def gpu():
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout.strip().split(',')
    return dict(used_mib=int(out[0]), util=int(out[1]))


def poke(srv):
    """Any call makes the service look at the fact files."""
    return h.tool(srv, action='stats')


def write_fact(srv, cfg, data, group, fact, ids):
    """Store one fact the way its group asks, read it back, and say what became of it."""
    row = dict(fact=fact['id'], group=group['id'], category=group['category'], write=fact['write'],
               chars=len(fact['content']), since=bool(fact.get('since')))
    since = fact.get('since') or ''
    if fact['write'] == 'tool':
        out = h.add(srv, dict(title=group['title'], content=fact['content']))
        row.update(status=out.get('status') or out.get('refused') or 'error',
                   said=sorted(k for k in EXTRA if out.get(k)))
        fact_id = out.get('fact_id') if out.get('status') == 'added' else None
    elif fact['write'] == 'file':
        before = set(h.rejected(data))
        h.new_file(data, fact['id'] + '.md', group['title'], fact['content'], since)
        poke(srv)
        got = h.rows(cfg, 'SELECT fact_id FROM facts WHERE content = ?', (fact['content'],))
        new = got and got[0]['fact_id'] not in ids.values()
        fact_id = got[0]['fact_id'] if new else None
        row.update(status='added' if new else 'refused_file' if set(h.rejected(data)) - before else 'not_taken',
                   said=[])
    else:  # a change of the group's first fact, through its file, with the day it started to hold
        old = ids.get(group['facts'][0]['id'])
        before = set(h.rejected(data))
        if old is None:
            row.update(status='no_fact', said=[])
            return row, None
        h.edit_file(data, old, fact['content'], since)
        poke(srv)
        now = h.stored(cfg, old)
        done = now and now['content'] == fact['content']
        row.update(status='changed' if done else 'refused_file' if set(h.rejected(data)) - before else 'not_taken',
                   said=[])
        fact_id = old if done else None
    if fact_id is not None:
        kept = h.stored(cfg, fact_id)
        read = h.tool(srv, action='get', fact_ids=[fact_id]).get('facts') or [{}]
        row.update(content_same=kept['content'].encode() == fact['content'].encode(),
                   get_same=(read[0].get('content') or '').encode() == fact['content'].encode(),
                   since_same=(kept['valid_from'] == since) if since else kept['valid_from'] is None,
                   title_kept=kept['tags'] == 'keywords: ' + group['title'], recorded_on=kept['recorded_on'])
    return row, fact_id


def seed(srv, cfg, data, groups):
    ids, rows = {}, []
    for n, group in enumerate(groups):
        for fact in group['facts']:
            row, fact_id = write_fact(srv, cfg, data, group, fact, ids)
            rows.append(row)
            if fact_id is not None:
                ids[fact['id']] = fact_id
        if n % 50 == 49:
            print('written', n + 1, 'groups', flush=True)
    return ids, rows


def present(group, ids):
    """The group's facts that are in the store, as (label, db id), one per stored fact."""
    seen, out = set(), []
    for fact in group['facts']:
        fact_id = ids.get(fact['id'])
        if fact_id is not None and fact_id not in seen:
            seen.add(fact_id)
            out.append((fact['id'], fact_id))
    return out


def judge_station(cfg, groups, ids):
    rows = []
    for group in groups:
        have = present(group, ids)
        if not have:
            continue
        for q in group['queries']:
            scores = h.judge(cfg, q['text'], [fact_id for _, fact_id in have])
            rows.append(dict(query=q['id'], group=group['id'], role=q['role'], target=q['target'],
                             facts=[label for label, _ in have], scores=scores))
    return rows


def lines_of(block):
    body = {int(i): text for i, text in h.BODY.findall(block)}
    listed = {int(i): text for i, text in h.POINTER.findall(block)}
    return body, listed


def display(block, facts_by_id):
    """What the block still shows of each fact's dates. facts_by_id: db id -> (label, content, marks, since, title)."""
    body, listed = lines_of(block)
    out = dict(body=[], pointer=[])
    for where, lines in (('body', body), ('pointer', listed)):
        for fact_id, text in lines.items():
            if fact_id not in facts_by_id:
                continue
            label, content, marks, since, title = facts_by_id[fact_id]
            flat = ' '.join(content.split())
            out[where].append(dict(fact=label, dated=bool(marks), kept=scoring.kept(text, marks),
                                   whole=flat in text, by_title=text.strip() == title,
                                   since_shown=bool(since) and since in text))
    return out


def service_station(srv, groups, ids, facts_by_id, tag, only=None, sources=SOURCES):
    by_db = {fact_id: label for label, fact_id in ids.items()}
    rows, full = [], []
    for n, group in enumerate(groups):
        if n % 100 == 99:
            print('recalled', n + 1, 'groups', flush=True)
        if only and group['category'] not in only:
            continue
        have = present(group, ids)
        for q in group['queries']:
            if q['role'] == 'q0' or not have:
                continue
            for source in sources:
                r = h.recall(srv, q['text'], source, f"{tag}-{source}-{q['id']}")
                shown = [by_db.get(i, f'?{i}') for i in r['shown']]
                listed = [by_db.get(i, f'?{i}') for i in r['ptr']]
                row = dict(query=q['id'], group=group['id'], role=q['role'], target=q['target'], source=source,
                           ms=r['ms'],
                           degraded=r['degraded'], reason=r['reason'], judge=r['judge'], shown=shown, ptr=listed,
                           display=display(r['block'], facts_by_id),
                           since_in_block=any(f.get('since') and f['since'] in r['block'] for f in group['facts']),
                           old_in_block=any(f['write'] == 'change' for f in group['facts'])
                           and group['facts'][0]['content'] in r['block'],
                           recorded_suffix='(recorded ' in r['block'])
                rows.append(row)
                full.append(dict(query=q['id'], source=source, text=q['text'], block=r['block']))
    return rows, full


def main(group_name, set_path, tag, full_dir, temp_dir):
    scoring.check()
    question_set = h.read(set_path)
    groups = question_set['groups']
    out, full_out = h.HERE / 'runs' / f'{tag}.json', Path(full_dir) / f'{tag}.json'
    assert not out.exists() and not full_out.exists(), 'this tag has run: results are not overwritten or spliced'
    out.parent.mkdir(exist_ok=True)
    full_out.parent.mkdir(parents=True, exist_ok=True)
    base, adapter, profile = h.GROUPS[group_name]
    meta = dict(group=group_name, tag=tag, set=question_set['set'], set_sha256=h.sha(set_path), profile=profile,
                adapter=h.sha(adapter), gpu_before=gpu(),
                scripts={p.name: h.sha(p) for p in (Path(__file__), h.HERE / 'harness.py', h.HERE / 'scoring.py')})
    data = Path(tempfile.mkdtemp(prefix=f'tf-{tag}-', dir=temp_dir))
    try:
        with h.service(data, group_name) as (srv, cfg, started):
            meta.update(load_s=started['load_s'], gpu_loaded=gpu())
            print('ready', group_name, profile, meta['gpu_loaded'], flush=True)
            ids, storage = seed(srv, cfg, data, groups)
            h.wait_index(cfg)
            facts_by_id = {}
            for group in groups:
                for fact in group['facts']:
                    if fact['id'] in ids:  # a changed fact shows its last text
                        facts_by_id[ids[fact['id']]] = (fact['id'], fact['content'], fact['marks'],
                                                         fact.get('since') or '', group['title'])
            start = time.monotonic()
            judged = judge_station(cfg, groups, ids)
            meta['judge_s'] = round(time.monotonic() - start, 1)
            print('judged', len(judged), meta['judge_s'], flush=True)
            start = time.monotonic()
            served, full = service_station(srv, groups, ids, facts_by_id, tag)
            meta.update(service_s=round(time.monotonic() - start, 1), gpu_after=gpu(),
                        health_end=h.client.call(srv, 'GET', '/v1/health', instance='benchmark')[1]['semantic'])
        dated = [g for g in groups if g['category'] in ('C8p', 'C9')]
        short, short_full = [], []
        if dated:  # the same store again, now with the recorded day appended to each recalled line
            with h.service(data, group_name, {'recall_source': 'short'}) as (srv, cfg, _):
                short, short_full = service_station(srv, groups, ids, facts_by_id, tag + '-short',
                                                    only=('C8p', 'C9'), sources=('explicit',))
    finally:
        time.sleep(2)
        shutil.rmtree(data, ignore_errors=True)
    meta['degraded'] = sum(r['degraded'] for r in served + short)
    meta['judge_not_run'] = sum(r['judge'] != 'ran' for r in served + short)
    h.write(full_out, dict(meta=meta, ids=ids, recalls=full, short=short_full))
    index = [dict(id=g['id'], category=g['category'], family=g.get('family', g['category']), lang=g['lang'],
                  kind=g['kind'], edge=g.get('edge', ''), formats=g.get('formats'), skeleton=g.get('skeleton'),
                  facts=[f['id'] for f in g['facts']]) for g in groups]
    h.write(out, dict(meta=meta, groups=index, storage=storage, judge=judged, service=served, short=short))
    print('done', tag, 'degraded', meta['degraded'], 'judge_not_run', meta['judge_not_run'], flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:6])
