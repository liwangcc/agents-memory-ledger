"""Score the R-A2 runs by plan.json, with R-A1's own score(), mcnemar(), verdict() and pooled().

    python report.py          # writes report.json from runs/ and runs-oldkw/
    python report.py --check  # recomputes and compares with the stored report.json

Explicit source only. Labels: original, and pooled once pooled.json exists (the registered verdict)."""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'recall-acceptance-20261216'))
import report as r1  # noqa: E402

M0, M1, M3 = 'ledger', 'ledger-2b-int8', 'ledger-2b-e3-int8'


def rows_of(run):
    return {r['qid']: (r['shown'], r['pointers']) for part in run['runs'] for r in part['rows']}


def arm(folder, questions, plain):
    out = {}
    for path in sorted((HERE / folder).glob('*.json')):
        run = json.loads(path.read_text(encoding='utf8'))
        rows = rows_of(run)
        assert set(rows) == set(questions), (path, 'not every question ran')
        times = sorted(r['ms'] for part in run['runs'] for r in part['rows'])
        out[run['mode']] = dict(all=r1.score(rows, questions),
                                no_target_keyword=r1.score({k: rows[k] for k in plain}, questions),
                                ms=dict(p50=times[len(times) // 2], p95=times[int(len(times) * .95)]),
                                hit_by_question={k: bool(set(questions[k]['yes']) & set(rows[k][0][:5]))
                                                 for k in questions if questions[k]['cat'] in r1.ANSWERABLE})
    return out


def judged(questions, plain):
    main, old = arm('runs', questions, plain), arm('runs-oldkw', questions, plain)
    result = dict(main={m: {k: v for k, v in s.items() if k != 'hit_by_question'} for m, s in main.items()},
                  old_guidance={m: {k: v for k, v in s.items() if k != 'hit_by_question'} for m, s in old.items()})
    pair = lambda a, b, s=main: r1.mcnemar([s[a]['hit_by_question'][k] for k in sorted(s[a]['hit_by_question'])],
                                           [s[b]['hit_by_question'][k] for k in sorted(s[a]['hit_by_question'])])
    if {M0, M3} <= set(main):
        result['M3_vs_M0'] = dict(**r1.verdict(main[M0]['all'], main[M3]['all']), mcnemar_hit=pair(M0, M3))
    if {M1, M3} <= set(main):
        a, b = main[M1]['all'], main[M3]['all']
        extra = b['hit'] - a['hit']
        result['M3_vs_M1'] = dict(extra_hits=extra, extra_convention_hits=b['convention_hit'] - a['convention_hit'],
                                  extra_wrong_bodies=b['wrong_body'] - a['wrong_body'],
                                  extra_empty_fired=b['empty_fired'] - a['empty_fired'],
                                  wrong_bodies_per_extra_hit=round((b['wrong_body'] - a['wrong_body']) / extra, 2)
                                  if extra > 0 else None, mcnemar_hit=pair(M1, M3))
    for m in set(main) & set(old):
        result.setdefault('guidance_change', {})[m] = {
            k: main[m]['all'][k] - old[m]['all'][k] for k in ('hit', 'convention_hit', 'wrong_body', 'empty_fired')}
    return result


def build():
    r1.check()
    labels = json.loads((HERE / 'labels.json').read_text(encoding='utf8'))
    plain = json.loads((HERE / 'no-keyword-questions.json').read_text(encoding='utf8'))['questions']
    for folder in ('runs', 'runs-oldkw'):
        for p in (HERE / folder).glob('*.json'):
            assert json.loads(p.read_text(encoding='utf8'))['set_sha256'] == labels['set_sha256'], p
    report = dict(set_sha256=labels['set_sha256'], no_target_keyword_questions=len(plain),
                  original=judged(labels['questions'], plain))
    pool = HERE / 'pooled.json'
    report['registered'] = 'pooled' if pool.exists() else 'original (pooled re-judging not done yet)'
    if pool.exists():
        report['pooled'] = judged(r1.pooled(labels['questions'], json.loads(pool.read_text(encoding='utf8'))), plain)
    return report


def main(flag=None):
    made = json.dumps(build(), ensure_ascii=False, indent=1, sort_keys=True)
    target = HERE / 'report.json'
    if flag == '--check':
        assert target.read_text(encoding='utf8') == made, 'report.json does not match the run records'
        print('report.json matches the run records')
        return
    target.write_text(made, encoding='utf8')
    print(made[:3000])


if __name__ == '__main__':
    main(*sys.argv[1:2])
