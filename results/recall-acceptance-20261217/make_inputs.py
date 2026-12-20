"""Cut one R-A2 design into what each role may see (PLAN.md section 2). Writes into <out dir>:
saver-Wn.json  facts {id, content}, shuffled (kind hidden)       -> step B (titles and keywords)
asker-Wn.json  persona and cards {id, lang, form, situation}    -> step C (messages)
labels-Wn.json the designer's labels {id, yes, decoys, unsure, why} -> step D, after its blind labels

    python make_inputs.py <design-Wn.json> <out dir>"""
import json
import random
import sys
from pathlib import Path

design = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
out, w = Path(sys.argv[2]), design['workspace']
out.mkdir(parents=True, exist_ok=True)
facts = [{'id': f['id'], 'content': f['content']} for f in design['facts']]
random.Random(w).shuffle(facts)  # the designers list facts by kind
dump = lambda name, obj: (out / f'{name}-{w}.json').write_text(json.dumps(obj, ensure_ascii=False, indent=1), 'utf-8')
dump('saver', {'workspace': w, 'lang': design['lang'], 'facts': facts})
dump('asker', {'workspace': w, 'lang': design['lang'], 'persona': design['persona'],
               'cards': [{k: c[k] for k in ('id', 'lang', 'form', 'situation')} for c in design['cards']]})
dump('labels', {'workspace': w, 'cards': [{k: c.get(k) or [] if k in ('unsure',) else c[k]
                                           for k in ('id', 'yes', 'decoys', 'unsure', 'why')} for c in design['cards']]})
print(w, 'inputs written')
