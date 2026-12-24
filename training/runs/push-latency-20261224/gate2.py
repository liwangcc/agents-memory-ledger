"""Whether what the first reading said of a fact tells the second hop to leave it: rules over hop.py's recordings that hold it ("alone").
    python gate2.py <first-*.jsonl> ..."""
import json, sys
from pathlib import Path

sets = {Path(p).stem: [r for r in map(json.loads, Path(p).read_text(encoding="utf-8").splitlines()) if not r["degraded"]] for p in sys.argv[1:]}
for name, rows in sets.items():
    read = [(f in r["yes"], s, r["alone"].get(f)) for r in rows for f, s, *_ in r["hop"]]; again = [x for x in read if x[2] is not None]; up = [x for x in read if x[1] >= 3.0]
    print(f"{name}: {len(rows)} messages, the hop ran for {sum(bool(r['hop']) for r in rows)} and read {len(read)} facts, {len(again)} of them read once already; given {len(up)} ({sum(x[0] for x in up)} right), of which read already {sum(x[2] is not None for x in up)}")
    print("   given, read already (right, after the hop, alone):", sorted(((x[0], x[1], x[2]) for x in up if x[2] is not None), key=lambda x: x[2]))
rules = {"all": lambda a, q, b: True, "none read already": lambda a, q, b: a is None, **{f"alone {t} or more, or not read": (lambda a, q, b, t=t: a is None or a >= t) for t in (-8, -7, -6, -5, -4, -3)}}
rules |= {f"{n}; not read: message {c} or closer": (lambda a, q, b, f=f, c=c: f(a, q, b) and (a is not None or q >= c)) for n, f in list(rules.items())[3:6] for c in (.35, .40)}
for rule, keep in rules.items():
    out = []
    for name, rows in sets.items():
        kept = [[(f in r["yes"], s) for f, s, q, b, w in r["hop"] if keep(r["alone"].get(f), q, b)] for r in rows]; n = lambda right, some: sum(y == right and s >= 3.0 for k in some for y, s in k); every = [[(f in r["yes"], s) for f, s, *_ in r["hop"]] for r in rows]
        out.append(f"{name} runs {sum(map(bool, kept)) / len(rows):.0%}, reads {sum(map(len, kept)) / len(rows):.1f} | right {n(True, kept)} of {n(True, every)}, wrong {n(False, kept)} of {n(False, every)}")
    print(f"{rule:58s}", "   ".join(out))
