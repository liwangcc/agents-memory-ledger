"""Score ra_run.py outputs (explicit only) with R-A1's pooled labels, via report.py's own score() and pooled().

    python ra_score.py <out dir>     # reads <out dir>/{kw,nokw}/<mode>.json

Facts shown that the pooled labels never covered count as wrong, as in report.py."""
import json
import sys
from pathlib import Path

import report

labels = json.loads((report.HERE / 'labels.json').read_text(encoding='utf8'))
questions = report.pooled(labels['questions'], json.loads((report.HERE / 'pooled.json').read_text(encoding='utf8')))
answerable = sorted(k for k, q in questions.items() if q['cat'] in report.ANSWERABLE)
COLS = ('hit', 'convention_hit', 'complete', 'wrong_body', 'empty_fired', 'decoy_body', 'pointer_only')
per_q = {}
print('| variant | mode | ' + ' | '.join(COLS) + ' | body/q | p50 ms |')
print('|' + '---|' * (len(COLS) + 4))
for path in sorted(Path(sys.argv[1]).glob('*/*.json')):
    run = json.loads(path.read_text(encoding='utf8'))
    parts = [p for p in run['runs'] if p['source'] == 'explicit']
    rows = {r['qid']: (r['shown'], r['pointers']) for part in parts for r in part['rows']}
    assert set(rows) == set(questions), path
    got = report.score(rows, questions)
    bodies = sum(len(v[0][:5]) for v in rows.values()) / len(rows)
    ms = sorted(r['ms'] for part in parts for r in part['rows'])
    print(f'| {path.parent.name} | {run["mode"]} | ' + ' | '.join(str(got[c]) for c in COLS)
          + f' | {bodies:.2f} | {ms[len(ms) // 2]} |')
    per_q[(path.parent.name, run['mode'])] = {k: bool(set(questions[k]['yes']) & set(rows[k][0][:5]))
                                             for k in answerable}
keys = sorted(per_q)
for i, a in enumerate(keys):
    for b in keys[i + 1:]:
        if a[0] == b[0]:  # same variant, different judge
            m = report.mcnemar([per_q[a][k] for k in answerable], [per_q[b][k] for k in answerable])
            print(a[0], a[1], 'vs', b[1], 'hit only-first/only-second', m['only_first'], m['only_second'], 'p', m['p'])
