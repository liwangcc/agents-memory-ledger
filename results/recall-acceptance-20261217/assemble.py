"""Assemble each R-A2 workspace from its four steps (PLAN.md section 2) into R-A1's workspace format, in the keeper's
directory. Prints counts and ids only, no sentence.

    python assemble.py <keeper dir> [<recategorize.json>]

Facts: the designer's content and kind, the saver's title and keywords. Questions: the asker's text, the designer's
category, language and reason, the labels after step D's adjudication. A question whose final labels no longer fit
its category is listed; <recategorize.json> ({question id: category}) records the keeper's decision for each."""
import json
import sys
from pathlib import Path

NAMES = [f'W{n}' for n in range(1, 9)]


def misfits(q):
    yes, decoys = q['yes'], q['decoys']
    return ((q['cat'] == 'E') != (not yes) or (q['cat'] == 'M' and not 2 <= len(yes) <= 3)
            or (q['cat'] == 'X' and not decoys))


def main(keeper, recat=None):
    keeper = Path(keeper)
    moved = json.loads(Path(recat).read_text(encoding='utf8')) if recat else {}
    load = lambda name: json.loads((keeper / name).read_text(encoding='utf8'))
    for w in NAMES:
        design, keys, asks, review = (load(f'{p}-{w}.json') for p in ('design', 'keys', 'asks', 'review'))
        assert set(keys) == {f['id'] for f in design['facts']} and set(asks) == set(review) == {
            c['id'] for c in design['cards']}, w
        facts = [dict(id=f['id'], kind=f['kind'], title=keys[f['id']]['title'], keywords=keys[f['id']]['keywords'],
                      content=f['content']) for f in design['facts']]
        queries = []
        for c in design['cards']:
            r = review[c['id']]
            q = dict(id=c['id'], cat=moved.get(c['id'], c['cat']), lang=c['lang'], text=asks[c['id']],
                     yes=list(r['yes']), decoys=[i for i in r['decoys'] if i not in r['yes']],
                     unsure=[i for i in (r.get('unsure') or []) if i not in r['yes']], why=c['why'])
            q['decoys'] = [i for i in q['decoys'] if i not in q['unsure']]
            queries.append(q)
        bad = [q['id'] for q in queries if misfits(q)]
        (keeper / f'{w}.json').write_text(json.dumps(dict(workspace=w, lang=design['lang'], domain=design['domain'],
                                                          facts=facts, queries=queries), ensure_ascii=False, indent=1),
                                          encoding='utf8')
        print(w, 'assembled; label/category misfits:', bad or 'none',
              '| changed by review:', sum(bool(r.get('changed')) for r in review.values()),
              '| flagged:', [k for k, r in review.items() if r.get('flag')] or 'none')


if __name__ == '__main__':
    main(*sys.argv[1:3])
