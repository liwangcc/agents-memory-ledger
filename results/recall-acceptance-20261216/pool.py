"""Pooled re-judging (PLAN.md section 6): every fact some run put in a body's top five that no label covers.

    python pool.py build <runs dir> <R-A1.json> <keeper dir>   # <keeper dir>/pool-blind.json and pool-key.json
    python pool.py merge <keeper dir>                          # pooled.json here, from <keeper dir>/pool-verdicts.json

pool-blind.json holds the question and fact text with no trace of which run or mode showed the fact, in a seeded
shuffle; it stays in the keeper's directory. The reviewer writes pool-verdicts.json as {pair id: YES | NO | UNSURE}.
pooled.json holds ids only."""
from pathlib import Path
import json
import random
import sys

HERE = Path(__file__).resolve().parent


def build(runs_dir, set_path, keeper):
    labels = json.loads((HERE / 'labels.json').read_text(encoding='utf8'))['questions']
    spaces = json.loads(Path(set_path).read_text(encoding='utf8'))['workspaces']
    facts = {f['id']: f for ws in spaces for f in ws['facts']}
    texts = {q['id']: q['text'] for ws in spaces for q in ws['queries']}
    pairs = set()
    for path in sorted(Path(runs_dir).glob('*.json')):
        for part in json.loads(path.read_text(encoding='utf8'))['runs']:
            for row in part['rows']:
                q = labels[row['qid']]
                known = set(q['yes']) | set(q['decoys']) | set(q.get('unsure', ()))
                pairs.update((row['qid'], f) for f in row['shown'][:5] if f not in known)
    order = sorted(pairs)
    random.Random(20261216).shuffle(order)
    key = {f'p{n:04d}': list(pair) for n, pair in enumerate(order, 1)}
    blind = [dict(pair=pid, question=texts[qid], fact_title=facts[fid]['title'], fact=facts[fid]['content'])
             for pid, (qid, fid) in key.items()]
    Path(keeper, 'pool-key.json').write_text(json.dumps(key, indent=1), encoding='utf8')
    Path(keeper, 'pool-blind.json').write_text(json.dumps(blind, ensure_ascii=False, indent=1), encoding='utf8')
    print('pairs', len(key))


def merge(keeper):
    key = json.loads(Path(keeper, 'pool-key.json').read_text(encoding='utf8'))
    verdicts = json.loads(Path(keeper, 'pool-verdicts.json').read_text(encoding='utf8'))
    assert set(verdicts) == set(key) and set(verdicts.values()) <= {'YES', 'NO', 'UNSURE'}
    out = {}
    for pid, (qid, fid) in sorted(key.items()):
        if verdicts[pid] != 'NO':
            out.setdefault(qid, dict(yes=[], unsure=[]))['yes' if verdicts[pid] == 'YES' else 'unsure'].append(fid)
    (HERE / 'pooled.json').write_text(json.dumps(out, indent=1, sort_keys=True), encoding='utf8')
    print('pairs', len(key), {v: list(verdicts.values()).count(v) for v in ('YES', 'NO', 'UNSURE')})


if __name__ == '__main__':
    build(*sys.argv[2:5]) if sys.argv[1] == 'build' else merge(sys.argv[2])
