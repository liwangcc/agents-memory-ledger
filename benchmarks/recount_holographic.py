"""Recount the archived upstream Holographic baseline from a pinned hermes-optimization checkout."""
import argparse
from collections import Counter
import json
from pathlib import Path


def count(root: Path) -> dict:
    labels = json.loads((root / 'pack/labels.json').read_bytes())
    result, ids = {}, {}
    for arm in ('nokw', 'kw'):
        totals, seen = Counter(), set()
        for path in sorted((root / 'vs-official/rows' / arm).glob('*.jsonl')):
            for line in path.read_bytes().splitlines():
                row = json.loads(line)
                qid = '|'.join(str(row[k]) for k in ('set', 'lang', 'qid'))
                if qid in seen:
                    raise ValueError(f'duplicate {qid}')
                seen.add(qid)
                label = labels[qid]
                shown = row['keys'] or []
                targets, top = set(label['targets']), set(shown[:5])
                conf = label['conf']
                real = label['kind'] == 'real'
                confused = ((conf['type'] == 'keys' and bool(top & set(conf['keys'])))
                            or (conf['type'] == 'nontarget' and bool(top - targets)))
                totals.update(rows=1, answerable=int(real and bool(targets)),
                              hit5=int(real and bool(top & targets)), shown=len(shown),
                              nontarget=len(shown) - len(set(shown) & targets),
                              noise=int(bool(shown) and (not targets or not real)), confused=int(real and confused))
        result[arm] = dict(totals)
        ids[arm] = seen
    if len(ids['kw']) != 618 or ids['kw'] != ids['nokw'] or any(r['answerable'] != 300 for r in result.values()):
        raise ValueError('not the same 618-row, 300-answerable comparison')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recall_race_dir', type=Path, help='path to the archived memory/recall-race directory')
    print(json.dumps(count(parser.parse_args().recall_race_dir), indent=2))
