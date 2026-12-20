"""Cut the R-A3 designs into what roles B (save) and C (ask) may see (PLAN.md section 2), into private/ for Gemini:
saver-Wn.json  facts {id, content}, shuffled (kind hidden)        -> step B
asker-Wn.json  persona and cards {id, lang, form, situation}     -> step C

    python make_inputs.py <keeper memory dir>

After steps B and C (the assembled Wn.json in the keeper's directory):
agentq-Wn.json  the user messages {id, lang, text}                -> step D (the agent's own recall query)
blind-Wn.json   facts {id, content} shuffled, messages {id, text} -> step E (Fable's blind labels)

    python make_inputs.py <keeper memory dir> later"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
out = HERE / 'private'
out.mkdir(exist_ok=True)
for n in range(1, 9) if sys.argv[2:] != ['later'] else []:
    design = json.loads((Path(sys.argv[1]) / f'recall-acceptance-3/design-W{n}.json').read_text(encoding='utf-8'))
    w = design['workspace']
    facts = [{'id': f['id'], 'content': f['content']} for f in design['facts']]
    random.Random(f'R-A3-{w}').shuffle(facts)  # the designers list facts by kind
    dump = lambda name, obj: (out / f'{name}-{w}.json').write_text(json.dumps(obj, ensure_ascii=False, indent=1), 'utf-8')
    dump('saver', {'workspace': w, 'lang': design['lang'], 'facts': facts})
    dump('asker', {'workspace': w, 'lang': design['lang'], 'persona': design['persona'],
                   'cards': [{k: c[k] for k in ('id', 'lang', 'form', 'situation')} for c in design['cards']]})
print('inputs written')
if sys.argv[2:] == ['later']:
    for n in range(1, 9):
        ws = json.loads((Path(sys.argv[1]) / f'recall-acceptance-3/W{n}.json').read_text(encoding='utf-8'))
        w, msgs = ws['workspace'], [{'id': q['id'], 'lang': q['lang'], 'text': q['text']} for q in ws['queries']]
        facts = [{'id': f['id'], 'content': f['content']} for f in ws['facts']]
        random.Random(f'R-A3-blind-{w}').shuffle(facts)  # the assembled set lists facts by kind
        dump = lambda name, obj: (out / f'{name}-{w}.json').write_text(json.dumps(obj, ensure_ascii=False, indent=1), 'utf-8')
        dump('agentq', {'workspace': w, 'queries': msgs})
        dump('blind', {'workspace': w, 'lang': ws['lang'], 'facts': facts,
                       'queries': [{'id': q['id'], 'text': q['text']} for q in msgs]})
    print('later inputs written')
