"""Near-duplicates of the R-A4 design facts (counts only, no sentence printed): between workspaces, against every file
under training/recall/ (the long-conversation stores and the long-fact drafts included), T-A1, T-A2, R-A1 to R-A3,
L-A1 and the time tests' seen files. Rule of results/time-fidelity-20261215/dedupe.py: char 5-grams, Jaccard >= 0.6.

    python dedupe_designs.py <keeper memory dir>"""
from itertools import combinations
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'results/time-fidelity-20261215'))
import dedupe as d  # noqa: E402


def main(keeper):
    keeper = Path(keeper)
    spaces = [json.loads((keeper / f'recall-acceptance-4/design-W{n}.json').read_text(encoding='utf8')) for n in range(1, 5)]
    facts = lambda ws: [f['content'] for f in ws['facts']]
    index = d.Index([t for ws in spaces for t in facts(ws)])
    report = {'facts': len(index.sets),
              'between_workspaces': sum(d.Index(facts(a)).hits(facts(b))[0] for a, b in combinations(spaces, 2))}
    training = [p for p in sorted(d.TRAINING.rglob('*')) if p.suffix in ('.json', '.jsonl', '.md', '.txt', '.csv', '.py')
                and 'blind-' not in str(p)]
    count, best = 0, 0.0
    for path in training:
        found, top = index.hits(d.texts_of(path))
        count, best = count + found, max(best, top)
    report['against_training'] = dict(files=len(training), near_duplicates=count, highest=best)
    for label, name in (('T-A1', 'time-acceptance-1.json'), ('T-A2', 'time-acceptance-2.json')):
        report['against_' + label] = dict(zip(('near_duplicates', 'highest'), index.hits(d.items_of(keeper / name))))
    for label in ('R-A1', 'R-A2', 'R-A3'):
        older = json.loads((keeper / f'recall-acceptance-{label[-1]}/{label}.json').read_text(encoding='utf8'))['workspaces']
        report['against_' + label] = dict(zip(('near_duplicates', 'highest'),
                                              index.hits([t for ws in older for t in facts(ws) + [q['text'] for q in ws['queries']]])))
    long = [json.loads(p.read_text(encoding='utf-8-sig')) for p in sorted((keeper / 'long-acceptance-1').glob('*-*-*.json'))]
    report['against_L-A1'] = dict(zip(('near_duplicates', 'highest'), index.hits(
        [t['text'] + ' ' + t.get('note', '') for lib in long for t in lib['turns']] + [q['question'] for lib in long for q in lib['questions']])))
    for path in d.SEEN:
        if path.exists():
            report['against_' + path.name] = dict(zip(('near_duplicates', 'highest'), index.hits(d.texts_of(path))))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
