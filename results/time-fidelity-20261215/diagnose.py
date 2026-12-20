"""Post-hoc diagnosis, written after the first results and not part of the lines plan.json fixed: where does a
wrong-time order at the service station come from, the judge or the rule that ranks the block?

    python diagnose.py collect <set.json> <temp dir>   # cosine and store-wide cosine rank of target and twin
    python diagnose.py report                           # diagnosis.json from the run records, and from that
                                                        # collection once it exists

The block is ordered by judged_recall.probability(strict, words, closest): `closest` (the fact is the store's nearest
by cosine) weighs as much as 4.3 points of the judge's logit. The vectors are BGE-M3's for every model group, so one
collection serves all of them."""
from collections import Counter
from pathlib import Path
import json
import shutil
import sys
import tempfile
import time

import harness as h
import scoring as s

TWIN = ('C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7')
LINED = ('C1', 'C2', 'C3', 'C4')
OUT = h.HERE / 'diagnosis-vector.json'


def collect(set_path, temp_dir):
    import run
    groups = h.read(set_path)['groups']
    assert not OUT.exists()
    data = Path(tempfile.mkdtemp(prefix='tf-diagnose-', dir=temp_dir))
    rows = []
    try:
        with h.service(data, 'M0') as (srv, cfg, _):
            ids, _ = run.seed(srv, cfg, data, groups)
            h.wait_index(cfg)
            url, store = h.sidecar.address(cfg), h.sidecar.store_id(h.database(cfg))
            for group in groups:
                have = run.present(group, ids)
                if len(have) != 2 or group['category'] not in (*TWIN, 'C8'):
                    continue
                wanted = [fact_id for _, fact_id in have]
                for q in group['queries']:
                    status, r = h.sidecar.send(url, store, '/judge', dict(query=q['text'], ids=wanted, k=0), timeout=30.)
                    assert status == 200, (status, r)
                    got = {f['fact_id']: f for f in r['facts']}
                    rows.append(dict(query=q['id'], group=group['id'], role=q['role'], target=q['target'],
                                     facts=[label for label, _ in have], cos=[got[i]['cos'] for i in wanted],
                                     rank=[got[i]['rank'] for i in wanted], facts_in_store=r['total']))
    finally:
        time.sleep(2)
        shutil.rmtree(data, ignore_errors=True)
    h.write(OUT, dict(set_sha256=h.sha(set_path), rows=rows))
    print('collected', len(rows))


def report():
    from agents_memory_ledger.engine.semantic import judged_recall
    plan = h.read(h.HERE / 'plan.json')
    vector = h.read(OUT) if OUT.exists() else None
    assert vector is None or vector['set_sha256'] == plan['sets']['T-A1']['sha256']
    by_query = {r['query']: r for r in vector['rows']} if vector else {}
    out = dict(note='post-hoc: not one of the registered lines', vector={} if vector else 'not collected', runs={})
    flip = (judged_recall._CLOSEST + judged_recall._WORDS) / judged_recall._STRICT  # the most the rule can outweigh

    def sides(row):
        at = row['facts'].index(row['target'])
        return at, 1 - at

    groups = None
    for tag in ('M0', 'M1', 'M2', 'M3'):
        path = h.HERE / 'runs' / f'T-A1-{tag}.json'
        if not path.exists():
            continue
        run = h.read(path)
        groups = {g['id']: g for g in run['groups']}
        strict = {r['query']: r for r in run['judge']}
        cells, cause, predicted, margins = Counter(), Counter(), Counter(), []
        for row in run['service']:
            group = groups[row['group']]
            if row['source'] != 'explicit' or group['category'] not in LINED or row['query'] not in strict:
                continue
            j = strict[row['query']]
            if len(j['facts']) != 2:
                continue
            t, o = sides(j)
            other = j['facts'][o]
            place = s.outcome(row['shown'], row['ptr'], row['target'], other)
            read = s.direction(j['scores'][t], j['scores'][o])
            cells[f'judge_{read}/{place}'] += 1
            if place in s.WRONG_TIME and read == 'right':  # the judge preferred the target, the block put the twin first
                margins.append(j['scores'][t] - j['scores'][o])
            if row['query'] not in by_query:
                continue
            v = by_query[row['query']]
            assert v['facts'] == j['facts']
            # the order the ranking rule gives from the judge-station logits and the cosine rank, words taken as equal
            p_target = judged_recall.probability(j['scores'][t], False, v['rank'][t] == 0)
            p_other = judged_recall.probability(j['scores'][o], False, v['rank'][o] == 0)
            guess = 'both_right_first' if p_target > p_other else 'both_wrong_first' if p_other > p_target else 'tie'
            if place in ('both_right_first', 'both_wrong_first'):
                predicted['agree' if guess == place else 'tie' if guess == 'tie' else 'differ'] += 1
            if place in s.WRONG_TIME:
                nearest = 'twin_is_nearest' if v['rank'][o] == 0 else 'target_is_nearest' if v['rank'][t] == 0 \
                    else 'neither_is_nearest'
                cause[f'judge_{read}/{nearest}'] += 1
        out['runs'][tag] = dict(
            judge_by_service=dict(sorted(cells.items())),
            judge_right_but_twin_first=dict(questions=len(margins), margin_median=s.middle(margins),
                                            margin_max=max(margins, default=None),
                                            within_what_the_rule_can_outweigh=sum(m <= flip for m in margins)),
            **(dict(wrong_time_by_cause=dict(sorted(cause.items())), rule_reproduces_order=dict(predicted))
               if vector else {}))
    out['weights'] = dict(strict=judged_recall._STRICT, closest=judged_recall._CLOSEST, words=judged_recall._WORDS,
                          closest_in_logits=round(judged_recall._CLOSEST / judged_recall._STRICT, 2),
                          closest_and_words_in_logits=round(flip, 2))
    for category in (*TWIN, 'C8') if vector else ():
        rows = [r for r in vector['rows'] if groups[r['group']]['category'] == category and r['role'] != 'q0']
        if not rows:
            continue
        right = sum(r['cos'][sides(r)[0]] > r['cos'][sides(r)[1]] for r in rows)
        ties = sum(r['cos'][0] == r['cos'][1] for r in rows)
        out['vector'][category] = dict(
            asked=len(rows), cosine_right=right, cosine_ties=ties, accuracy=s.rate(right, len(rows)),
            target_is_nearest=sum(r['rank'][sides(r)[0]] == 0 for r in rows),
            twin_is_nearest=sum(r['rank'][sides(r)[1]] == 0 for r in rows),
            both_in_nearest_five=sum(max(r['rank']) < 5 for r in rows),
            gap_median=s.middle(abs(r['cos'][0] - r['cos'][1]) for r in rows))
    if vector:
        lined = [r for r in vector['rows'] if groups[r['group']]['category'] in LINED and r['role'] != 'q0']
        right = sum(r['cos'][sides(r)[0]] > r['cos'][sides(r)[1]] for r in lined)
        out['vector']['C1-C4'] = dict(asked=len(lined), cosine_right=right, accuracy=s.rate(right, len(lined)),
                                      twin_is_nearest=sum(r['rank'][sides(r)[1]] == 0 for r in lined))
    (h.HERE / 'diagnosis.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf8')
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    collect(*sys.argv[2:4]) if sys.argv[1] == 'collect' else report()
