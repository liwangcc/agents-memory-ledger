"""Step D's blind input for one workspace: facts {id, content} shuffled (kind hidden) and the asker's messages.

    python make_label_input.py <memory dir> <Wn>"""
import json
import random
import sys
from pathlib import Path

root, w = Path(sys.argv[1]), sys.argv[2]
design = json.loads((root / f'design-{w}.json').read_text(encoding='utf-8'))
asks = json.loads((root / f'asks-{w}.json').read_text(encoding='utf-8'))
cards = {c['id']: c for c in design['cards']}
assert set(asks) == set(cards), (w, 'asks do not cover the cards')
facts = [{'id': f['id'], 'content': f['content']} for f in design['facts']]
random.Random(w + 'label').shuffle(facts)
(root / 'in' / f'blind-in-{w}.json').write_text(json.dumps({
    'workspace': w, 'facts': facts,
    'questions': [{'id': q, 'lang': cards[q]['lang'], 'text': asks[q]} for q in sorted(asks)]},
    ensure_ascii=False, indent=1), encoding='utf-8')
print(w, 'blind input written:', len(facts), 'facts,', len(asks), 'questions')
