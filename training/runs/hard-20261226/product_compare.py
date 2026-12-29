"""The whole product, two folders of records (play.py, play_acts.py) set by set: each set whole, and only the half no limit was picked on (PICK.md); topics drawn again.
    python product_compare.py <folder of play.py> <sets.json> <plan.json of pick_hard.py> <records a> <records b> [--said]"""
import json, sys
from pathlib import Path
T = Path(__file__).resolve().parent; corpus, sets, plan, a, b = map(Path, sys.argv[1:6]); sys.path[:0] = [str(T), str(T.parent / 'push-context-20261224'), str(corpus)]
from pick_hard import halves
from replay import interval, tell as plain
from play import load, tell as labelled
tell = lambda m, given: labelled(m, given) if 'labels' in m else (lambda r, w: (r, 0, w))(*plain(m, given))
ACTS = '--said' not in sys.argv  # what was given at a tool's act counts too; --said: only what was given with the message
all_of = lambda r: list(dict.fromkeys([*r['given'], *(f for _, ids, _ in r.get('acted') or () for f in ids)])) if ACTS else r['given']
every, plan = (json.loads(p.read_text(encoding='utf-8')) for p in (sets, plan)); side = halves(plan)
PICKED = dict(D1=('01', '02', '03'), W1h=('06',), W2h=('06',), **{'W1h-long': ('06',), 'W2h-long': ('06',)}, W3h=('27', '28'), D2=('01', '02'))  # the banks limits were picked on; talks and "two" were never picked on
NEW = ('D1', 'W1h', 'W2h', 'W3h', 'D2', 'W1h-long', 'W2h-long'); OLD = ('old', 'gpt', 'dated', 'one', 'alone', 'chat', 'two'); keep = {}
def line(name, rows):
    if not rows: return
    g = [r[0] for r in rows]; s = lambda i: sum(r[i] for r in rows); d = lambda i, j: [r[j] - r[i] for r in rows]; mark = lambda i, j, up: (lambda t: ' **better**' if (int(t[1:].split(' to ')[0]) > 0) == up and int(t[1:].split(' to ')[0]) * int(t[:-1].split(' to ')[1]) > 0 else ' !!WORSE' if int(t[1:].split(' to ')[0]) * int(t[:-1].split(' to ')[1]) > 0 else '')(interval(d(i, j), g))
    print(f"{name:22s} {len(rows):5d} | right {s(1):4d} -> {s(2):4d} {interval(d(1, 2), g):12s}{mark(1, 2, True):11s} | wrong {s(3):4d} -> {s(4):4d} {interval(d(3, 4), g)}{mark(3, 4, False)}")
for name in (*NEW, *OLD, 'W1h-talks', 'W2h-talks'):
    if not (a / f'{name}.jsonl').exists() or not (b / f'{name}.jsonl').exists(): print(name, 'not there'); continue
    x, y = load(a / f'{name}.jsonl'), load(b / f'{name}.jsonl'); rows = []; look = []
    for s in every[name]:
        for m in s['messages']:
            if m.get('skip') or m['id'] not in x or m['id'] not in y or x[m['id']]['degraded'] or y[m['id']]['degraded']: continue
            p, q = tell(m, all_of(x[m['id']])), tell(m, all_of(y[m['id']])); r = (m.get('group') or m['id'], p[0], q[0], p[2], q[2]); rows.append(r)
            if (s['store'][-2:] not in PICKED[name]) if name in PICKED else side.get((name, m['id']), 0) == 1 if name in OLD and name != 'two' else True: look.append(r)
    line(name, rows); line(name + ' (unseen half)', look) if len(look) < len(rows) else None; keep[name] = rows, look
    free = [sum(sum(m['labels'].get(f) is None for f in all_of(r[m['id']])) for s in every[name] for m in s['messages'] if 'labels' in m and m['id'] in x and m['id'] in y) for r in (x, y)]; print(f'      given though nobody labelled them: {free[0]} -> {free[1]}') if any(free) else None
for title, some in (('new sets', NEW), ('old sets', OLD)):
    for i, half in enumerate(('', ' (unseen half)')): line(title + half, [r for n in some if n in keep for r in keep[n][i]])
