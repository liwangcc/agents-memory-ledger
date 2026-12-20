"""Recompute report.json from the sentence-free run records in runs/, by the lines plan.json fixed beforehand.

    python report.py            # writes report.json
    python report.py --check    # recomputes and compares with the stored report.json"""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

import scoring as s

HERE = Path(__file__).resolve().parent
ORDER = ('C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C8p', 'C9')
TWIN = ('C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7')
LINED = ('C1', 'C2', 'C3', 'C4')
RUNS = ('M0', 'M1', 'M2', 'M3')


def load(prefix, tag):
    path = HERE / 'runs' / f'{prefix}-{tag}.json'
    return json.loads(path.read_text(encoding='utf8')) if path.exists() else None


def whole(run):
    """The groups whose two facts are both in the store as facts of their own."""
    status = {r['fact']: r['status'] for r in run['storage']}
    return {g['id'] for g in run['groups'] if all(status.get(f) == 'added' for f in g['facts'])}


def storage(run):
    out = {}
    for category in ORDER:
        rows = [r for r in run['storage'] if r['category'] == category]
        kept = [r for r in rows if 'content_same' in r]
        out[category] = dict(facts=len(rows), status=dict(Counter(r['status'] for r in rows)),
                             lookalike_notice=sum(bool(r['said']) for r in rows),
                             text_changed=sum(not r['content_same'] for r in kept),
                             read_back_changed=sum(not r['get_same'] for r in kept),
                             since_written=sum(r['since'] for r in rows),
                             since_changed=sum(not r['since_same'] for r in kept),
                             title_lost=sum(not r['title_kept'] for r in kept))
    days, ok = sorted({r['recorded_on'] for r in run['storage'] if 'recorded_on' in r}), whole(run)
    return dict(by_category=out, recorded_on=days,
                groups_whole={c: sum(g['category'] == c and g['id'] in ok for g in run['groups']) for c in ORDER})


def judged(run):
    """Per group: how the judge read each question, the date pull and the no-date noise."""
    groups, ok, by = {g['id']: g for g in run['groups']}, whole(run), defaultdict(dict)
    for row in run['judge']:
        by[row['group']][row['role']] = row
    out = {}
    for gid, roles in by.items():
        group = groups[gid]
        if gid not in ok or group['category'] not in (*TWIN, 'C8'):
            continue
        marks, gaps = {}, {}
        for role, row in roles.items():
            if role == 'q0':
                continue
            assert row['facts'] == group['facts'], gid
            scores = dict(zip(row['facts'], row['scores']))
            other = next(f for f in row['facts'] if f != row['target'])
            marks[role] = s.direction(scores[row['target']], scores[other])
            gaps[role] = scores[row['target']] - scores[other]
        entry = dict(marks=marks, gaps=gaps)
        if 'qa' in roles and 'qb' in roles:
            entry['pull'] = s.pull(roles['qa']['scores'], roles['qb']['scores'])
        if 'q0' in roles:
            entry['noise'] = abs(roles['q0']['scores'][0] - roles['q0']['scores'][1])
        out[gid] = entry
    return out


def judge_row(entries):
    marks = [m for e in entries for m in e['marks'].values()]
    return dict(groups=len(entries), asked=len(marks), right=marks.count('right'), ties=marks.count('tie'),
                accuracy=s.rate(marks.count('right'), len(marks)),
                groups_all_right=sum(all(m == 'right' for m in e['marks'].values()) for e in entries),
                pull_median=s.middle(e['pull'] for e in entries if 'pull' in e),
                noise_median=s.middle(e['noise'] for e in entries if 'noise' in e))


def split(run, entries, key):
    groups = {g['id']: g for g in run['groups']}
    parts = defaultdict(list)
    for gid, entry in entries.items():
        parts[key(groups[gid])].append(entry)
    return {name: parts[name] for name in sorted(parts, key=str)}


def judge_tables(run):
    entries = judged(run)
    groups = {g['id']: g for g in run['groups']}
    lined = {gid: e for gid, e in entries.items() if groups[gid]['category'] in LINED}
    asked = sum(len(e['marks']) for e in lined.values())
    right = sum(m == 'right' for e in lined.values() for m in e['marks'].values())
    roles = defaultdict(list)
    for gid, e in entries.items():
        if groups[gid]['category'] == 'C8':
            for role, mark in e['marks'].items():
                roles[role].append(mark)
    return dict(
        by_category={k: judge_row(v) for k, v in split(run, entries, lambda g: g['category']).items()},
        by_language={k: judge_row(v) for k, v in split(run, lined, lambda g: g['lang']).items()},
        edges={k: judge_row(v) for k, v in split(run, entries, lambda g: g['edge'] or 'plain').items()
               if k != 'plain'},
        c4_formats={k: judge_row(v) for k, v in split(run, {i: e for i, e in entries.items()
                    if groups[i]['category'] == 'C4'}, lambda g: '/'.join(g['formats'])).items()},
        by_family={k: judge_row(v) for k, v in split(run, {i: e for i, e in entries.items()
                   if groups[i]['category'] in ('C5', 'C7')}, lambda g: g['family']).items()},
        c8_roles={role: dict(asked=len(m), right=m.count('right')) for role, m in sorted(roles.items())},
        lined=dict(groups=len(lined), asked=asked, right=right, accuracy=s.rate(right, asked),
                   interval=s.interval([(sum(m == 'right' for m in e['marks'].values()), len(e['marks']))
                                        for e in lined.values()])))


def served(run, source):
    """Per group and role: where the target and its twin ended up; for a single stored fact, where it ended up."""
    groups, ok, out = {g['id']: g for g in run['groups']}, whole(run), defaultdict(dict)
    for row in run['service']:
        if row['source'] != source:
            continue
        group = groups[row['group']]
        if group['category'] in (*TWIN, 'C8'):
            if group['id'] in ok:
                other = next(f for f in group['facts'] if f != row['target'])
                out[group['id']][row['role']] = s.outcome(row['shown'], row['ptr'], row['target'], other)
        else:
            mine = set(group['facts'])
            place = 'shown' if mine & set(row['shown'][:s.TOP]) else 'pointer' if mine & set(row['ptr']) else 'absent'
            out[group['id']][row['role']] = place
    return out


def service_row(entries, names):
    marks = Counter(m for e in entries for m in e.values())
    asked = sum(marks.values())
    row = dict(groups=len(entries), asked=asked, **{name: marks[name] for name in names})
    if names is s.OUTCOMES:
        hit, wrong = sum(marks[n] for n in s.HIT), sum(marks[n] for n in s.WRONG_TIME)
        row.update(hit=hit, hit_rate=s.rate(hit, asked), wrong_time=wrong, wrong_time_rate=s.rate(wrong, asked),
                   groups_all_hit=sum(all(m in s.HIT for m in e.values()) for e in entries))
    return row


def service_tables(run, source):
    entries, groups = served(run, source), {g['id']: g for g in run['groups']}
    parts = defaultdict(list)
    for gid, entry in entries.items():
        parts[groups[gid]['category']].append(entry)
    lined = [e for gid, e in entries.items() if groups[gid]['category'] in LINED]
    times = sorted(r['ms'] for r in run['service'] if r['source'] == source)
    return dict(by_category={c: service_row(parts[c], s.SINGLE if c in ('C8p', 'C9') else s.OUTCOMES)
                             for c in ORDER if parts[c]},
                c4_formats={k: service_row(v, s.OUTCOMES) for k, v in split(
                    run, {i: e for i, e in entries.items() if groups[i]['category'] == 'C4'},
                    lambda g: '/'.join(g['formats'])).items()},
                lined=service_row(lined, s.OUTCOMES),
                ms=dict(p50=times[len(times) // 2], p95=times[int(len(times) * .95)]) if times else None)


def display(run):
    """What the blocks still showed of the dates, over every recall of the run."""
    body = [f for r in run['service'] for f in r['display']['body'] if f['dated']]
    listed = [f for r in run['service'] for f in r['display']['pointer'] if f['dated']]
    groups = {g['id']: g for g in run['groups']}
    dated = [r for r in run['service'] if groups[r['group']]['category'] in ('C8p', 'C9')]
    changed = [r for r in run['service'] if groups[r['group']]['category'] == 'C8p']
    return dict(body_lines=len(body), body_date_lost=sum(not f['kept'] for f in body),
                pointer_lines=len(listed), pointer_date_lost=sum(not f['kept'] for f in listed),
                pointer_by_title=sum(f['by_title'] for f in listed),
                since_recalls=len(dated), since_shown=sum(r['since_in_block'] for r in dated),
                # added after the first run: the day in the block can be another fact's own text
                since_on_own_line=sum(f['since_shown'] for r in dated + run['short']
                                      for f in r['display']['body'] + r['display']['pointer']),
                changed_recalls=len(changed), old_text_shown=sum(r['old_in_block'] for r in changed),
                short_recalls=len(run['short']), short_since_shown=sum(r['since_in_block'] for r in run['short']),
                short_recorded_suffix=sum(r['recorded_suffix'] for r in run['short']))


def paired(first, second):
    """McNemar over the groups both runs scored: (only the first right, only the second right, p, point gap)."""
    both = sorted(set(first) & set(second))
    only_first = sum(first[g] and not second[g] for g in both)
    only_second = sum(second[g] and not first[g] for g in both)
    gap = s.rate(sum(second[g] for g in both), len(both)) - s.rate(sum(first[g] for g in both), len(both))
    p = s.mcnemar(only_first, only_second)
    verdict = 'not_separated' if p >= .05 or abs(gap) < 5 else 'candidate_better' if gap > 0 else 'candidate_worse'
    return dict(groups=len(both), first_right=sum(first[g] for g in both), second_right=sum(second[g] for g in both),
                only_first=only_first, only_second=only_second, p=round(p, 6), gap_points=round(gap, 2),
                verdict=verdict)


def all_right(run, categories, station):
    groups = {g['id']: g for g in run['groups']}
    if station == 'judge':
        entries = {gid: all(m == 'right' for m in e['marks'].values()) for gid, e in judged(run).items()}
    else:
        entries = {gid: all(m in s.HIT for m in e.values()) for gid, e in served(run, 'explicit').items()}
    return {gid: flag for gid, flag in entries.items() if groups[gid]['category'] in categories}


def flips(first, second):
    """How often the order of target and twin differs between two runs of the same adapter."""
    one, two = judged(first), judged(second)
    pairs = [(one[g]['gaps'][role], two[g]['gaps'][role]) for g in sorted(set(one) & set(two)) for role in one[g]['gaps']]
    sign = lambda x: (x > 0) - (x < 0)
    flipped = sum(sign(a) != sign(b) for a, b in pairs)
    moved = [abs(a - b) for a, b in pairs]
    return dict(pairs=len(pairs), flipped=flipped, flip_rate=s.rate(flipped, len(pairs)),
                mean_move=round(sum(moved) / len(moved), 4), max_move=round(max(moved), 4))


def build(prefix='T-A1', plan=None):
    s.check()
    plan = plan or json.loads((HERE / 'plan.json').read_text(encoding='utf8'))
    runs = {tag: run for tag in RUNS if (run := load(prefix, tag))}
    report = dict(set_sha256=plan['sets']['T-A1']['sha256'], runs={})
    for tag, run in runs.items():
        meta = run['meta']
        assert meta['set_sha256'] == plan['sets']['T-A1']['sha256'], tag
        assert meta['adapter'] == plan['groups'][tag]['adapter_sha256'] and meta['profile'] == plan['groups'][tag]['profile']
        assert meta['degraded'] == 0 and meta['judge_not_run'] == 0, (tag, 'a degraded run does not count')
        report['runs'][tag] = dict(
            meta={k: meta[k] for k in ('profile', 'adapter', 'load_s', 'gpu_before', 'gpu_loaded', 'gpu_after',
                                       'judge_s', 'service_s', 'degraded', 'judge_not_run', 'scripts')},
            storage=storage(run), judge=judge_tables(run),
            service={source: service_tables(run, source) for source in ('explicit', 'person')},
            display=display(run))
    verdicts = {}
    if 'M0' in runs:
        store, shown = report['runs']['M0']['storage']['by_category'], [report['runs'][t]['display'] for t in runs]
        parts = dict(stored_text_or_since_changed=sum(v['text_changed'] + v['read_back_changed'] + v['since_changed']
                                                      for v in store.values()),
                     body_date_lost=sum(d['body_date_lost'] for d in shown),
                     pointer_date_lost=sum(d['pointer_date_lost'] for d in shown))
        verdicts['R1'] = dict(**parts, total=sum(parts.values()), passed=sum(parts.values()) == 0)
    verdicts['R2'] = {tag: dict(accuracy=r['judge']['lined']['accuracy'], interval=r['judge']['lined']['interval'],
                                verdict=s.read_verdict(r['judge']['lined']['accuracy']),
                                c5_accuracy=r['judge']['by_category'].get('C5', {}).get('accuracy'))
                      for tag, r in report['runs'].items()}
    if 'M0' in runs and 'M1' in runs:
        verdicts['R3'] = {station: paired(all_right(runs['M0'], LINED, station), all_right(runs['M1'], LINED, station))
                          for station in ('judge', 'service')}
        verdicts['R3_all_twins'] = {station: paired(all_right(runs['M0'], TWIN, station),
                                                    all_right(runs['M1'], TWIN, station))
                                    for station in ('judge', 'service')}
    if 'M1' in runs and 'M2' in runs:
        gap = abs(report['runs']['M1']['judge']['by_category']['C1']['accuracy']
                  - report['runs']['M2']['judge']['by_category']['C1']['accuracy'])
        row = flips(runs['M1'], runs['M2'])
        verdicts['R4'] = dict(**row, c1_gap_points=round(gap, 2), passed=row['flip_rate'] <= 2 and gap <= 3)
    verdicts['R5'] = {tag: dict(wrong_time=r['service']['explicit']['lined']['wrong_time'],
                                asked=r['service']['explicit']['lined']['asked'],
                                rate=r['service']['explicit']['lined']['wrong_time_rate'],
                                passed=r['service']['explicit']['lined']['wrong_time_rate'] <= 5)
                      for tag, r in report['runs'].items()}
    report['verdicts'] = verdicts
    return report


if __name__ == '__main__':
    made = json.dumps(build(), ensure_ascii=False, indent=1, sort_keys=True)
    path = HERE / 'report.json'
    if '--check' in sys.argv:
        assert path.read_text(encoding='utf8') == made, 'report.json does not match the run records'
        print('report.json matches the run records')
    else:
        path.write_text(made, encoding='utf8')
        print('written', path.name)
