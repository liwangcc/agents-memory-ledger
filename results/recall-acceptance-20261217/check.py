"""Check the eight R-A2 workspaces, count near-duplicates, then merge the set and export its labels. Counts only: no
sentence of the set, of the training data or of a seen file is printed or written to the repository. R-A1's check.py
with the keyword shape of the current tool guidance (3-8, each at most 40 characters), R-A1 among the compared sets,
and the share of answerable questions that hold a target fact's keyword verbatim (R-A1: 137 of 192).

    python check.py <workspace dir> <T-A1.json> <T-A2.json> <R-A1.json>          # check and count, write check.json
    python check.py <workspace dir> <T-A1.json> <T-A2.json> <R-A1.json> --seal   # also write R-A2.json, labels.json

The near-duplicate rule is results/time-fidelity-20261215/dedupe.py's: char 5-grams, Jaccard >= 0.6."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
HOME = HERE.parents[1]
sys.path[:0] = [str(HOME / 'results/time-fidelity-20261215'), str(HOME / 'src')]
import dedupe as d  # noqa: E402
from agents_memory_ledger import config  # noqa: E402
from agents_memory_ledger.core import Memory  # noqa: E402
from agents_memory_ledger.engine.holographic.screen import _fact_problem, _secret_in  # noqa: E402

KINDS = {'rule': 20, 'fact': 15, 'pref': 10, 'decoy': 15}
CATS = {'T': 10, 'D': 6, 'M': 4, 'X': 4, 'E': 6}
NAMES = [f'W{n}' for n in range(1, 9)]


def problems(ws):
    """What is wrong with one workspace's shape and labels; empty when it is well formed."""
    out, name, lang = [], ws['workspace'], ws['lang']
    facts, queries = ws['facts'], ws['queries']
    ids = [f['id'] for f in facts]
    if Counter(f['kind'] for f in facts) != Counter(KINDS) or len(facts) != 60:
        out.append('fact kinds')
    if Counter(q['cat'] for q in queries) != Counter(CATS) or len(queries) != 30:
        out.append('question categories')
    if sum(q['lang'] != lang for q in queries) != 2:
        out.append('other-language questions')
    if len(set(ids)) != 60 or len({q['id'] for q in queries}) != 30:
        out.append('ids not unique')
    if not all(i.startswith(name + '-f') for i in ids) or not all(q['id'].startswith(name + '-q') for q in queries):
        out.append('id prefix')
    for f in facts:
        if (len(f['content']) > 200 or not f['title'] or len(f['title']) > 40 or not 3 <= len(f['keywords']) <= 8
                or any(len(k) > 40 for k in f['keywords'])):
            out.append('fact shape ' + f['id'])
        if _fact_problem(f['content']):  # the service would refuse it and the run would stop
            out.append('screen refuses ' + f['id'])
    if len({f['content'] for f in facts}) != 60:
        out.append('repeated fact text')
    for q in queries:
        yes, decoys, unsure = set(q['yes']), set(q['decoys']), set(q.get('unsure', ()))
        if not yes | decoys | unsure <= set(ids) or yes & decoys or unsure & (yes | decoys):
            out.append('labels ' + q['id'])
        if (q['cat'] == 'E') != (not yes) or (q['cat'] == 'M' and not 2 <= len(yes) <= 3):
            out.append('yes count ' + q['id'])
        if q['cat'] == 'X' and not decoys:
            out.append('no decoy ' + q['id'])
        if _secret_in(q['text']):  # such a question skips the semantic path
            out.append('screen skips ' + q['id'])
    return out


def refused(ws):
    """The facts the product's own write path does not add, tried in a temp store with no model loaded (the run
    adds them the same way and stops at the first refusal)."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        cfg = config.load(Path(tmp), {})
        mem = Memory(cfg.data_dir, config.engine_settings(cfg), mapped_facts=cfg.values['storage']['mapped_facts'],
                     reminders_enabled=False)
        try:
            return [f['id'] for f in ws['facts'] if mem.call('fact_store', dict(
                action='add', title=f['title'], origin='said', content=f['content'], keywords=f['keywords']),
                agent='benchmark').get('status') != 'added']
        finally:
            mem.close()


def texts(ws):
    return [f['content'] for f in ws['facts']] + [q['text'] for q in ws['queries']]


def keyword_share(spaces):
    """Answerable questions whose text holds some target fact's keyword verbatim, case-folded."""
    hits = total = 0
    for ws in spaces:
        facts = {f['id']: f for f in ws['facts']}
        for q in ws['queries']:
            if q['cat'] != 'E':
                total += 1
                hits += any(k.casefold() in q['text'].casefold() for y in q['yes'] for k in facts[y]['keywords'])
    return dict(questions=total, holding_a_target_keyword=hits)


def main(folder, first, second, earlier, seal=False):
    folder = Path(folder)
    spaces = [json.loads((folder / f'{n}.json').read_text(encoding='utf8')) for n in NAMES]
    report = {'rule': 'char 5-gram Jaccard >= 0.6 after NFKC, casefold, single spaces', 'workspaces': {}}
    bad = 0
    for ws in spaces:
        found = problems(ws) + ['write path refuses ' + i for i in refused(ws)]
        bad += len(found)
        report['workspaces'][ws['workspace']] = dict(problems=found, facts=len(ws['facts']),
                                                     questions=len(ws['queries']))
    every = [t for ws in spaces for t in texts(ws)]
    index = d.Index(every)
    report['sentences'] = len(index.sets)
    report['between_workspaces'] = sum(d.Index(texts(a)).hits(texts(b))[0] for a, b in combinations(spaces, 2))
    report['within_workspace_info'] = {ws['workspace']: sum(
        1 for x, y in combinations([d.grams(t) for t in texts(ws)], 2) if 5 * len(x & y) >= 3 * len(x | y))
        for ws in spaces}
    training = [p for p in sorted(d.TRAINING.rglob('*')) if p.suffix in ('.json', '.jsonl', '.md', '.txt', '.csv', '.py')]
    count, best = 0, 0.0
    for path in training:
        found, top = index.hits(d.texts_of(path))
        count, best = count + found, max(best, top)
    report['against_training'] = dict(files=len(training), near_duplicates=count, highest=best)
    for label, path in (('T-A1', first), ('T-A2', second)):
        report['against_' + label] = dict(zip(('near_duplicates', 'highest'), index.hits(d.items_of(path))))
    older = json.loads(Path(earlier).read_text(encoding='utf8'))['workspaces']
    report['against_R-A1'] = dict(zip(('near_duplicates', 'highest'), index.hits([t for ws in older for t in texts(ws)])))
    report['keywords_in_questions'] = keyword_share(spaces)
    for path in d.SEEN:
        report['against_' + path.name] = dict(zip(('near_duplicates', 'highest'), index.hits(d.texts_of(path))))
    dirty = report['between_workspaces'] + sum(v['near_duplicates'] for k, v in report.items()
                                               if k.startswith('against_'))
    report['clean'] = bad == 0 and dirty == 0
    (HERE / 'check.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf8')
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if seal:
        assert report['clean'], 'fix the workspaces first'
        merged = folder / 'R-A2.json'
        assert not merged.exists(), 'sealed already'
        merged.write_text(json.dumps({'set': 'R-A2', 'workspaces': spaces}, ensure_ascii=False, indent=1),
                          encoding='utf8')
        labels = {'set_sha256': hashlib.sha256(merged.read_bytes()).hexdigest(),
                  'facts': {f['id']: f['kind'] for ws in spaces for f in ws['facts']},
                  'questions': {q['id']: dict(workspace=ws['workspace'], cat=q['cat'], lang=q['lang'],
                                              yes=q['yes'], decoys=q['decoys'], unsure=q.get('unsure', []))
                                for ws in spaces for q in ws['queries']}}
        (HERE / 'labels.json').write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding='utf8')
        print('sealed', labels['set_sha256'])
    return 0 if report['clean'] else 1


if __name__ == '__main__':
    raise SystemExit(main(*sys.argv[1:5], seal='--seal' in sys.argv))
