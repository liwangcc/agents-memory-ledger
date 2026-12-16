"""Score the R-A1 runs against labels.json by the lines PLAN.md section 6 fixed (registered in plan.json).

    python report.py <runs dir>          # writes report.json from <runs dir>/<mode>.json
    python report.py <runs dir> --check  # recomputes and compares with the stored report.json"""
from math import comb
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
ANSWERABLE = ('T', 'D', 'M', 'X')
# metric -> (tie margin, higher is better)
LINES = {'hit': (3, True), 'convention_hit': (2, True), 'empty_fired': (2, False), 'wrong_body': (3, False),
         'decoy_body': (3, False)}


def score(rows, labels):
    """The section 6 counts over one source's rows ({qid: shown top five}) and the questions' labels."""
    out = dict(hit=0, convention_hit=0, complete=0, wrong_body=0, empty_fired=0, decoy_body=0, pointer_only=0,
               asked=len(rows))
    for qid, (shown, pointers) in rows.items():
        q = labels[qid]
        yes, decoys, unsure, top = set(q['yes']), set(q['decoys']), set(q.get('unsure', ())), shown[:5]
        out['decoy_body'] += len(decoys & set(top))
        if q['cat'] == 'E':
            out['empty_fired'] += bool(set(top) - unsure)  # an arguable fact alone does not count as a misfire
            continue
        hit = bool(yes & set(top))
        out['hit'] += hit
        out['convention_hit'] += hit and q['cat'] == 'T'
        out['complete'] += q['cat'] == 'M' and yes <= set(top)
        out['wrong_body'] += len(set(top) - yes - unsure)
        out['pointer_only'] += not hit and bool(yes & set(pointers))
    return out


def mcnemar(first, second):
    """Exact two-sided McNemar p over paired booleans."""
    b = sum(x and not y for x, y in zip(first, second))
    c = sum(y and not x for x, y in zip(first, second))
    n = b + c
    return dict(only_first=b, only_second=c,
                p=1.0 if n == 0 else round(min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n), 6))


def verdict(base, cand):
    """Pass when no metric loses beyond its tie margin and at least one wins beyond it."""
    rows = {}
    for name, (margin, up) in LINES.items():
        gain = (cand[name] - base[name]) * (1 if up else -1)
        rows[name] = dict(base=base[name], candidate=cand[name], gain=gain,
                          result='win' if gain > margin else 'lose' if gain < -margin else 'tie')
    results = [r['result'] for r in rows.values()]
    return dict(lines=rows, passed='lose' not in results and 'win' in results)


def check():
    labels = {'a': dict(cat='T', yes=['f1'], decoys=['f9'], unsure=['f8']), 'b': dict(cat='E', yes=[], decoys=['f2']),
              'c': dict(cat='M', yes=['f3', 'f4'], decoys=[]), 'd': dict(cat='E', yes=[], decoys=[], unsure=['f7'])}
    got = score({'a': (['f9', 'f1', 'f8'], []), 'b': (['f2'], []), 'c': (['f3'], ['f4']), 'd': (['f7'], [])}, labels)
    assert got == dict(hit=2, convention_hit=1, complete=0, wrong_body=1, empty_fired=1, decoy_body=2,
                       pointer_only=0, asked=4), got
    assert mcnemar([True, False, False], [True, True, True]) == dict(only_first=0, only_second=2, p=0.5)
    base = dict(hit=150, convention_hit=40, empty_fired=10, wrong_body=100, decoy_body=20)
    assert verdict(base, dict(base, hit=154))['passed']
    assert not verdict(base, dict(base, hit=154, wrong_body=104))['passed']
    assert not verdict(base, dict(base, hit=153))['passed']
    two = {'a': dict(cat='T', yes=['f1'], decoys=[]), 'e': dict(cat='E', yes=[], decoys=[], unsure=['f4'])}
    after = pooled(two, {'a': dict(yes=['f2'], unsure=['f5']), 'e': dict(yes=['f3'], unsure=[])})
    assert after['a']['yes'] == ['f1', 'f2'] and after['a']['unsure'] == ['f5'] and after['e']['yes'] == []
    assert after['e']['unsure'] == ['f4', 'f3'] and two['a']['yes'] == ['f1']


def pooled(questions, additions):
    """The labels after pooled re-judging: YES and UNSURE verdicts on shown, unlabelled facts are added."""
    out = {k: dict(q, yes=list(q['yes']), unsure=list(q.get('unsure', ()))) for k, q in questions.items()}
    for qid, add in additions.items():
        assert not set(add['yes'] + add['unsure']) & set(out[qid]['yes'] + out[qid]['unsure'] + out[qid]['decoys'])
        if out[qid]['cat'] != 'E':  # an empty question keeps no yes: a fact judged YES there counts as arguable
            out[qid]['yes'] += add['yes']
        else:
            out[qid]['unsure'] += add['yes']
        out[qid]['unsure'] += add['unsure']
    return out


def tables(runs, questions):
    """Per mode and source: the section 6 counts overall and by category, language and workspace."""
    modes, per_question = {}, {}
    for run in runs:
        mode, sources = run['mode'], {}
        for source in ('explicit', 'person'):
            rows = {r['qid']: (r['shown'], r['pointers']) for part in run['runs'] if part['source'] == source
                    for r in part['rows']}
            assert set(rows) == set(questions), (mode, source, 'not every question ran')
            parts = {'all': rows}
            for key in ('cat', 'lang', 'workspace'):
                for value in sorted({q[key] for q in questions.values()}):
                    parts[f'{key}:{value}'] = {k: v for k, v in rows.items() if questions[k][key] == value}
            sources[source] = {name: score(part, questions) for name, part in parts.items()}
            if source == 'explicit':
                per_question[mode] = {k: bool(set(questions[k]['yes']) & set(v[0][:5])) for k, v in rows.items()}
            times = sorted(r['ms'] for part in run['runs'] if part['source'] == source for r in part['rows'])
            sources[source]['ms'] = dict(p50=times[len(times) // 2], p95=times[int(len(times) * .95)])
        modes[mode] = sources
    return modes, per_question


def judged(runs, questions):
    """Tables, and the M1-against-M0 verdict on explicit when both ran."""
    modes, per_question = tables(runs, questions)
    out = dict(modes=modes)
    if {'ledger', 'ledger-2b-int8'} <= set(modes):
        base, cand = (modes[m]['explicit']['all'] for m in ('ledger', 'ledger-2b-int8'))
        answerable = sorted(k for k, q in questions.items() if q['cat'] in ANSWERABLE)
        tasks = [k for k in answerable if questions[k]['cat'] == 'T']
        out['verdict'] = dict(
            **verdict(base, cand),
            mcnemar_hit=mcnemar([per_question['ledger'][k] for k in answerable],
                                [per_question['ledger-2b-int8'][k] for k in answerable]),
            mcnemar_convention_hit=mcnemar([per_question['ledger'][k] for k in tasks],
                                           [per_question['ledger-2b-int8'][k] for k in tasks]))
    return out


def build(runs_dir):
    """Original labels; pooled labels once pooled.json exists (the registered verdict); each also without the
    questions blind review flagged."""
    check()
    labels = json.loads((HERE / 'labels.json').read_text(encoding='utf8'))
    flagged = {q for ws in json.loads((HERE / 'review.json').read_text(encoding='utf8')).values() for q in ws['flagged']}
    runs = [json.loads(p.read_text(encoding='utf8')) for p in sorted(Path(runs_dir).glob('*.json'))]
    assert all(run['set_sha256'] == labels['set_sha256'] for run in runs)
    variants = {'original': labels['questions']}
    pool = HERE / 'pooled.json'
    if pool.exists():
        variants['pooled'] = pooled(labels['questions'], json.loads(pool.read_text(encoding='utf8')))
    report = dict(set_sha256=labels['set_sha256'], flagged=sorted(flagged),
                  registered='pooled' if 'pooled' in variants else 'original (pooled re-judging not done yet)')
    for name, questions in variants.items():
        kept = {k: q for k, q in questions.items() if k not in flagged}
        report[name] = dict(all=judged(runs, questions), without_flagged=judged(
            [dict(run, runs=[dict(part, rows=[r for r in part['rows'] if r['qid'] in kept]) for part in run['runs']])
             for run in runs], kept))
    return report


def main(runs_dir, flag=None):
    made = json.dumps(build(runs_dir), ensure_ascii=False, indent=1, sort_keys=True)
    target = HERE / 'report.json'
    if flag == '--check':
        assert target.read_text(encoding='utf8') == made, 'report.json does not match the run records'
        print('report.json matches the run records')
        return
    target.write_text(made, encoding='utf8')
    print(made[:2000])


if __name__ == '__main__':
    main(*sys.argv[1:3])
