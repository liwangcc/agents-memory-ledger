"""Write the reviewers' final labels into the R-A1 workspaces and count how far blind review agreed with the writers.

    python apply_review.py <workspace dir>

Each W<n>.json is kept as W<n>.orig.json first, then gets yes, decoys and unsure from review/review-W<n>.json.
Writes review.json here with counts and question ids only (the reviewers' notes stay in the workspace dir)."""
from pathlib import Path
import json
import shutil
import sys

HERE = Path(__file__).resolve().parent


def main(folder):
    folder = Path(folder)
    summary = {}
    for n in range(1, 9):
        path, orig = folder / f'W{n}.json', folder / f'W{n}.orig.json'
        review = json.loads((folder / 'review' / f'review-W{n}.json').read_text(encoding='utf8'))
        blind = json.loads((folder / 'review' / f'blind-labels-W{n}.json').read_text(encoding='utf8'))
        if not orig.exists():
            shutil.copyfile(path, orig)
        ws = json.loads(orig.read_text(encoding='utf8'))
        same_yes = changed = 0
        for q in ws['queries']:
            final = review['queries'][q['id']]
            assert sorted(blind[q['id']]['yes']) == sorted(final['blind_yes']), q['id']
            same_yes += set(final['blind_yes']) == set(q['yes'])
            new = dict(yes=final['final_yes'], decoys=final['final_decoys'], unsure=final['final_unsure'])
            changed += any(set(new[k]) != set(q.get(k, ())) for k in new)
            q.update(new)
        path.write_text(json.dumps(ws, ensure_ascii=False, indent=1), encoding='utf8')
        summary[f'W{n}'] = dict(blind_yes_identical=same_yes, questions_changed=changed,
                                unsure=sum(len(q['unsure']) for q in ws['queries']),
                                flagged=sorted({f['qid'] for f in review.get('flags', [])}))
    (HERE / 'review.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf8')
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
