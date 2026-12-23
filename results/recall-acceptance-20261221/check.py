"""Assemble the R-A4 workspaces (designer's facts and labels, saver's titles and keywords, asker's text) in the keeper's
directory, then run R-A2's checks on them: shape (facts up to 450 characters here), the write path, near-duplicates (R-A3 and
L-A1 added to the compared sets),
the share of questions holding a target keyword. Counts and ids only. Labels here are the designer's; the final ones
come after step F. Writes check.json here.

    python check.py <keeper memory dir>"""
from itertools import combinations
from pathlib import Path
import importlib.util
import json
import sys

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('ra2check', HERE.parent / 'recall-acceptance-20261217/check.py')
ra2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ra2)
d = ra2.d
NAMES = [f'W{n}' for n in range(1, 5)]


def assemble(keeper):
    folder, spaces = keeper / 'recall-acceptance-4', []
    for w in NAMES:
        load = lambda p: json.loads((folder / f'{p}-{w}.json').read_text(encoding='utf8'))
        design, keys, asks = load('design'), load('keys'), load('asks')
        keys = {f['id']: f for f in keys['facts']}
        asks = {q['id']: q['text'] for q in asks['queries']}
        assert set(keys) == {f['id'] for f in design['facts']} and set(asks) == {c['id'] for c in design['cards']}, w
        ws = dict(workspace=w, lang=design['lang'],
                  facts=[dict(id=f['id'], kind=f['kind'], title=keys[f['id']]['title'],
                              keywords=keys[f['id']]['keywords'], content=f['content']) for f in design['facts']],
                  queries=[dict(id=c['id'], cat=c['cat'], tag=c.get('tag'), lang=c['lang'], text=asks[c['id']],
                                yes=c['yes'], decoys=c['decoys'], unsure=c.get('unsure') or [], why=c['why'])
                           for c in design['cards']])
        (folder / f'{w}.json').write_text(json.dumps(ws, ensure_ascii=False, indent=1), encoding='utf8')
        spaces.append(ws)
    return spaces


def main(keeper):
    keeper = Path(keeper)
    spaces = assemble(keeper)
    report = {'rule': 'char 5-gram Jaccard >= 0.6 after NFKC, casefold, single spaces', 'workspaces': {}}
    bad = 0
    for ws in spaces:
        long = {'fact shape ' + f['id'] for f in ws['facts'] if 200 < len(f['content']) <= 450 and f['title']
                and len(f['title']) <= 40 and 3 <= len(f['keywords']) <= 8 and all(len(k) <= 40 for k in f['keywords'])}
        found = [p for p in ra2.problems(ws) if p not in long] + ['write path refuses ' + i for i in ra2.refused(ws)]
        bad += len(found)
        report['workspaces'][ws['workspace']] = found
    index = d.Index([t for ws in spaces for t in ra2.texts(ws)])
    report['sentences'] = len(index.sets)
    report['between_workspaces'] = sum(d.Index(ra2.texts(a)).hits(ra2.texts(b))[0] for a, b in combinations(spaces, 2))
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
        report['against_' + label] = dict(zip(('near_duplicates', 'highest'), index.hits([t for ws in older for t in ra2.texts(ws)])))
    long = [json.loads(p.read_text(encoding='utf-8-sig')) for p in sorted((keeper / 'long-acceptance-1').glob('*-*-*.json'))]
    report['against_L-A1'] = dict(zip(('near_duplicates', 'highest'), index.hits(
        [t['text'] + ' ' + t.get('note', '') for lib in long for t in lib['turns']] + [q['question'] for lib in long for q in lib['questions']])))
    for path in d.SEEN:
        if path.exists():
            report['against_' + path.name] = dict(zip(('near_duplicates', 'highest'), index.hits(d.texts_of(path))))
    report['keywords_in_questions'] = ra2.keyword_share(spaces)
    dirty = report['between_workspaces'] + sum(v['near_duplicates'] for k, v in report.items() if k.startswith('against_'))
    report['clean'] = bad == 0 and dirty == 0
    (HERE / 'check.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf8')
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
