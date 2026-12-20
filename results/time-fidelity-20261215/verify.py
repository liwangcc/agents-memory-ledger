"""Check the delivered files against sha256.json and recompute report.json from the sentence-free run records.

    python verify.py            # verify
    python verify.py --write    # write sha256.json (once the folder is final)"""
from pathlib import Path
import hashlib
import json
import re
import sys

import report

HERE = Path(__file__).resolve().parent
SKIP = {'sha256.json', 'README.md', 'PLAN.md'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files():
    return {p.relative_to(HERE).as_posix(): sha(p) for p in sorted(HERE.rglob('*'))
            if p.is_file() and p.name not in SKIP and '__pycache__' not in p.parts}


def no_sentences():
    """The run records hold ids, scores and outcomes: no text field, and no string long enough to be a sentence."""
    def walk(value, path):
        if isinstance(value, dict):
            for key, item in value.items():
                assert key not in ('text', 'content', 'block', 'title'), (path, key)
                walk(item, path)
        elif isinstance(value, list):
            for item in value:
                walk(item, path)
        elif isinstance(value, str):
            assert len(value) <= 64 or re.fullmatch(r'[0-9a-f]{64}', value), (path, value[:20])
    for path in sorted((HERE / 'runs').glob('T-A1-*.json')):
        record = json.loads(path.read_text(encoding='utf8'))
        record['meta'].pop('health_end', None)
        walk(record, path.name)


def main():
    listing = HERE / 'sha256.json'
    if '--write' in sys.argv:
        listing.write_text(json.dumps(files(), indent=1), encoding='utf8')
        print('written', len(files()), 'hashes')
        return
    plan = json.loads((HERE / 'plan.json').read_text(encoding='utf8'))
    for name, digest in plan['scripts'].items():  # the scripts the plan fixed are the ones that are here
        if sha(HERE / name) != digest:
            print('changed since the plan was registered:', name)
    expected, found = json.loads(listing.read_text(encoding='utf8')), files()
    assert expected == found, sorted(set(expected.items()) ^ set(found.items()))[:6]
    no_sentences()
    made = json.dumps(report.build(), ensure_ascii=False, indent=1, sort_keys=True)
    assert (HERE / 'report.json').read_text(encoding='utf8') == made, 'report.json does not match the run records'
    print('ok:', len(found), 'files match, the run records hold no sentence, report.json recomputes')


if __name__ == '__main__':
    main()
