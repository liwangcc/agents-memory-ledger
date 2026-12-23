"""Apply step F (the user's adjudication) to the assembled R-A4 workspaces, add step D's agent queries, recategorize
questions whose labels no longer fit, and seal: R-A4.json in the keeper's directory, labels.json here (ids only).

    python finalize.py <keeper memory dir>           # dry run: counts and misfits
    python finalize.py <keeper memory dir> --seal

Y puts the fact in `yes` (out of decoys and unsure), N takes it out of `yes` (a designer's decoy stays a decoy),
? puts it in `unsure`. Pairs not on the sheet, or on it without a verdict, keep the designer's label."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# questions whose adjudicated labels left their category: none in R-A4
RECAT = {}


def misfit(q):
    return ((q['cat'] == 'E') != (not q['yes']) or (q['cat'] == 'M' and not 2 <= len(q['yes']) <= 4)
            or (q['cat'] == 'X' and not q['decoys']))


def main(keeper, seal=False):
    folder = Path(keeper) / 'recall-acceptance-4'
    items = json.loads((folder / 'adjudicate-items.json').read_text(encoding='utf-8'))
    verdict = json.loads((folder / 'adjudicate-verdicts.json').read_text(encoding='utf-8'))
    calls = {(it['qid'], it['fid']): verdict[str(it['n'])] for it in items if str(it['n']) in verdict}
    spaces, changed = [], 0
    for n in range(1, 5):
        ws = json.loads((folder / f'W{n}.json').read_text(encoding='utf-8'))
        agent = {q['id']: q['prompt'] for q in json.loads((folder / f'aquery-W{n}.json').read_text(encoding='utf-8'))['queries']}
        for q in ws['queries']:
            before = (list(q['yes']), list(q['decoys']), list(q['unsure']))
            for (qid, fid), v in calls.items():
                if qid != q['id']:
                    continue
                q['yes'] = [i for i in q['yes'] if i != fid]
                q['unsure'] = [i for i in q['unsure'] if i != fid]
                if v == 'Y':
                    q['yes'].append(fid)
                    q['decoys'] = [i for i in q['decoys'] if i != fid]
                elif v == '?':
                    q['unsure'].append(fid)
                    q['decoys'] = [i for i in q['decoys'] if i != fid]
            changed += before != (q['yes'], q['decoys'], q['unsure'])
            q['cat'] = RECAT.get(q['id'], q['cat'])
            q['agent'] = agent[q['id']]
        spaces.append(ws)
    bad = [q['id'] for ws in spaces for q in ws['queries'] if misfit(q)]
    print('questions changed by adjudication', changed, '| misfits', bad or 'none')
    if not seal:
        return
    assert not bad, 'recategorize first'
    merged = folder / 'R-A4.json'
    assert not merged.exists(), 'sealed already'
    merged.write_text(json.dumps({'set': 'R-A4', 'workspaces': spaces}, ensure_ascii=False, indent=1), encoding='utf-8')
    labels = {'set_sha256': hashlib.sha256(merged.read_bytes()).hexdigest(), 'recategorized': RECAT,
              'facts': {f['id']: f['kind'] for ws in spaces for f in ws['facts']},
              'questions': {q['id']: dict(workspace=ws['workspace'], cat=q['cat'], tag=q['tag'], lang=q['lang'],
                                          yes=q['yes'], decoys=q['decoys'], unsure=q['unsure'])
                            for ws in spaces for q in ws['queries']}}
    (HERE / 'labels.json').write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding='utf-8')
    print('sealed', labels['set_sha256'])


if __name__ == '__main__':
    main(sys.argv[1], seal='--seal' in sys.argv)
