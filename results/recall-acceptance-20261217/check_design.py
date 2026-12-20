"""Shape check of one R-A2 design file (counts only, no sentence printed).

    python check_design.py <design-Wn.json>..."""
import json
import sys
from collections import Counter

KINDS = {'rule': 20, 'fact': 15, 'pref': 10, 'decoy': 15}
CATS = {'T': 10, 'D': 6, 'M': 4, 'X': 4, 'E': 6}

for path in sys.argv[1:]:
    d = json.load(open(path, encoding='utf-8'))
    w, lang, facts, cards = d['workspace'], d['lang'], d['facts'], d['cards']
    ids = {f['id'] for f in facts}
    bad = []
    if Counter(f['kind'] for f in facts) != Counter(KINDS) or len(ids) != 60:
        bad.append('fact kinds/ids')
    if any(len(f['content']) > 200 for f in facts):
        bad.append('long fact')
    if len({f['content'] for f in facts}) != 60:
        bad.append('repeated fact')
    if Counter(c['cat'] for c in cards) != Counter(CATS) or len({c['id'] for c in cards}) != 30:
        bad.append('card cats/ids')
    if sum(c['lang'] != lang for c in cards) != 2:
        bad.append('other-language cards')
    for c in cards:
        y, dcy, u = set(c['yes']), set(c['decoys']), set(c.get('unsure') or [])
        if not (y | dcy | u) <= ids or y & dcy or u & (y | dcy):
            bad.append('labels ' + c['id'])
        if (c['cat'] == 'E') != (not y) or (c['cat'] == 'M' and not 2 <= len(y) <= 3) or (c['cat'] == 'X' and not dcy):
            bad.append('cat labels ' + c['id'])
        if c['form'] not in ('task', 'question') or not c['situation'] or not c['why']:
            bad.append('card fields ' + c['id'])
    used = {i for c in cards for i in c['yes']}
    rp = [f['id'] for f in facts if f['kind'] in ('rule', 'pref')]
    print(w, lang, 'ok' if not bad else bad, f"| rule/pref used as yes {sum(i in used for i in rp)}/30",
          f"| decoys used as yes {sum(f['id'] in used for f in facts if f['kind'] == 'decoy')}",
          f"| persona {'yes' if d.get('persona') else 'MISSING'}")
