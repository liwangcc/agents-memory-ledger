"""Count near-duplicates between the time-fidelity sets and everything they must be clean of. Counts only: no
sentence of a set, of the training data or of a seen file is printed or written.

    python dedupe.py <T-A1.json> <T-A2.json> [out.json]

The rule is the repository's (training/train.py keep_split, docs/EVAL-PROTOCOL.md section 15): NFKC, casefold,
whitespace runs as one space, character 5-grams, Jaccard >= 0.6."""
from collections import Counter, defaultdict
from pathlib import Path
import ast
import json
import sys
import unicodedata

HOME = Path(__file__).resolve().parents[2]
SEEN = [HOME / 'results/recall-followup-20261214/challenge.py', HOME / 'results/recall-followup-20261214/controls.json',
        HOME / 'results/midpoint-validation-20261214/fixtures.json',
        Path(__file__).with_name('rehearsal.json'), Path(__file__).with_name('probes.json')]
TRAINING = HOME / 'training/recall'


def grams(text):
    text = ' '.join(unicodedata.normalize('NFKC', text).casefold().split())
    return frozenset(text[p:p + 5] for p in range(max(1, len(text) - 4)))


def strings(value):
    """Every string in a JSON value, keys included."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)


def texts_of(path):
    """The strings of a data file: JSON values, JSON lines, a script's string constants, a document's lines."""
    raw = path.read_text(encoding='utf8', errors='replace')
    if path.suffix == '.json':
        return list(strings(json.loads(raw)))
    if path.suffix == '.jsonl':
        return [s for line in raw.split('\n') if line.strip() for s in strings(json.loads(line))]
    if path.suffix == '.py':
        return [n.value for n in ast.walk(ast.parse(raw)) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    return raw.split('\n')


def items_of(path):
    """A set's own sentences: every fact and every question."""
    groups = json.loads(Path(path).read_text(encoding='utf8'))['groups']
    return [f['content'] for g in groups for f in g['facts']] + [q['text'] for g in groups for q in g['queries']]


class Index:
    def __init__(self, items):
        self.sets = [grams(t) for t in dict.fromkeys(items)]
        self.posting = defaultdict(list)
        for n, own in enumerate(self.sets):
            for gram in own:
                self.posting[gram].append(n)

    def hits(self, texts):
        """(how many of the indexed sentences have a near-duplicate among *texts*, the highest Jaccard seen)."""
        hit, best = set(), 0.0
        for text in set(texts):
            if len(text) < 5:
                continue
            other = grams(text)
            common = Counter(n for gram in other for n in self.posting.get(gram, ()))
            for n, shared in common.items():
                union = len(other) + len(self.sets[n]) - shared
                best = max(best, shared / union)
                if 5 * shared >= 3 * union:
                    hit.add(n)
        return len(hit), round(best, 4)


def main(first, second, out=None):
    sets = {'T-A1': items_of(first), 'T-A2': items_of(second)}
    training = [p for p in sorted(TRAINING.rglob('*')) if p.suffix in ('.json', '.jsonl', '.md', '.txt', '.csv', '.py')]
    report = {'rule': 'char 5-gram Jaccard >= 0.6 after NFKC, casefold, single spaces',
              'training_files': len(training), 'seen_files': [p.name for p in SEEN if p.exists()]}
    for name, items in sets.items():
        index = Index(items)
        rows = {'sentences': len(index.sets)}
        other = next(n for n in sets if n != name)
        rows['against_' + other] = dict(zip(('near_duplicates', 'highest'), index.hits(sets[other])))
        count, best, read = 0, 0.0, 0
        hit_total = set()
        for path in training:
            texts = texts_of(path)
            read += len(texts)
            found, top = index.hits(texts)
            count, best = count + found, max(best, top)
        rows['against_training'] = dict(near_duplicates=count, highest=best, strings_read=read)
        for path in SEEN:
            if path.exists():
                rows['against_' + path.name] = dict(zip(('near_duplicates', 'highest'), index.hits(texts_of(path))))
        report[name] = rows
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if out:
        Path(out).write_text(text, encoding='utf8')
    print(text)
    dirty = sum(v['near_duplicates'] for rows in report.values() if isinstance(rows, dict)
                for v in rows.values() if isinstance(v, dict))
    return 1 if dirty else 0


if __name__ == '__main__':
    raise SystemExit(main(*sys.argv[1:4]))
