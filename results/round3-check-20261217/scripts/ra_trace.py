"""Offline replay of traced R-A1 gates (trace/sitecustomize.py): check the replay matches the service, split the
misses by stage, and sweep the show threshold per judge. Counts only; no sentence is printed.

    python ra_trace.py <R-A1.json> <trace.jsonl>...      (PYTHONPATH: src;results/recall-acceptance-20261216)

Labels are R-A1's pooled ones (report.pooled); a fact shown only at a looser threshold was never pooled, so it counts
as wrong, as in report.py: the looser points are pessimistic for every judge alike."""
import json
import sys
from pathlib import Path

import report
from agents_memory_ledger.engine.semantic import judged_recall as jr

import os

LABELS = Path(os.environ.get('LABELS_DIR', report.HERE))  # R-A1's labels unless another set's folder is given
labels = json.loads((LABELS / 'labels.json').read_text(encoding='utf8'))
QUESTIONS = (report.pooled(labels['questions'], json.loads((LABELS / 'pooled.json').read_text(encoding='utf8')))
             if (LABELS / 'pooled.json').exists() else labels['questions'])


def replay(rec, add=jr.ADD, keep=jr.KEEP, strict_w=jr._STRICT, bias=jr._BIAS):
    """decide() with other constants; the base's checks (addable) are the traced answers."""
    block, room, words, ok = set(rec['base']), len(rec['base']) < rec['cap'], set(rec['words']), set(rec['addable'])
    shown = []
    for f in rec['rows']:
        if f['strict'] is None and f['fact_id'] not in block:
            continue
        z = strict_w * f['strict'] + jr._WORDS * (f['fact_id'] in words) + jr._CLOSEST * (f['rank'] == 0) + bias
        p = 1 / (1 + 2.718281828459045 ** -z)
        if f['fact_id'] in block:
            ok_ = p >= keep
        else:
            today = room and f['rank'] == 0 and (f['cos'] or 0.0) >= rec['tau']
            ok_ = rec['ask'] and (p >= add or (today and p >= keep)) and f['fact_id'] in ok
        if ok_:
            shown.append((p, f['fact_id']))
    shown.sort(key=lambda x: -x[0])
    return [i for _, i in shown[:rec['cap']]]


def load(set_path, trace):
    """{qid: record} for one traced run; ids in records are Ledger fact ids, mapped back to the set's by add order."""
    data = json.loads(Path(set_path).read_text(encoding='utf-8'))
    qid = {(q['text']): q['id'] for ws in data['workspaces'] for q in ws['queries']}
    out = {}
    for line in Path(trace).read_text(encoding='utf-8').splitlines():
        rec = json.loads(line)
        out[qid[rec['query']]] = rec
    return data, out


def fact_ids(data):
    """Ledger numbers facts 1.. per temp store in add order: one store per workspace."""
    return {ws['workspace']: {n + 1: f['id'] for n, f in enumerate(ws['facts'])} for ws in data['workspaces']}


def main(set_path, *traces):
    for trace in traces:
        data, recs = load(set_path, trace)
        ids = fact_ids(data)
        ws_of = {q['id']: ws['workspace'] for ws in data['workspaces'] for q in ws['queries']}
        name = lambda q, i: ids[ws_of[q]][i]
        same = sum(replay(r) == r['shown'] for r in recs.values())
        print(f'== {Path(trace).stem}: {len(recs)} traced of {len(QUESTIONS)}; replay matches {same}')
        # miss stages for answerable questions at the service's own output
        stages = {'shown': 0, 'judged_low': 0, 'near_unread': 0, 'not_candidate': 0, 'untraced': 0}
        for q, lab in QUESTIONS.items():
            if lab['cat'] not in report.ANSWERABLE:
                continue
            yes, rec = set(lab['yes']), recs.get(q)
            if rec is None:
                stages['untraced'] += 1
                continue
            rows = {name(q, f['fact_id']): f for f in rec['rows']}
            if yes & {name(q, i) for i in rec['shown'][:5]}:
                stages['shown'] += 1
            elif any(y in rows and rows[y]['strict'] is not None for y in yes):
                stages['judged_low'] += 1
            elif any(y in rows for y in yes):
                stages['near_unread'] += 1
            else:
                stages['not_candidate'] += 1
        print('  answerable by stage:', stages)
        print('  t      hit conv wrong empty decoy')
        for t in (0.05, 0.08, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6):
            rows = {q: ([name(q, i) for i in replay(recs[q], t, t)] if q in recs else [], []) for q in QUESTIONS}
            s = report.score(rows, QUESTIONS)
            print(f'  {t:<6} {s["hit"]:>3} {s["convention_hit"]:>4} {s["wrong_body"]:>5} {s["empty_fired"]:>5}'
                  f' {s["decoy_body"]:>5}')


if __name__ == '__main__':
    main(*sys.argv[1:])
