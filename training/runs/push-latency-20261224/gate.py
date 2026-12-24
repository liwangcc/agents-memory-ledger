"""Which candidates of the second hop need no reading: rules over what costs nothing (their cosine to the message and to the facts they were reached
from, the words they share), tried on hop.py's recordings. A rule may lose nothing the judge gives (3.0 or more) on any set.
    python gate.py <hop-*.jsonl> ..."""
import json, sys
from pathlib import Path

sets = {Path(p).stem[4:]: [r for r in map(json.loads, Path(p).read_text(encoding="utf-8").splitlines()) if not r["degraded"]] for p in sys.argv[1:]}
print("given by the hop (cos to the message, to the bridge, words shared as [facts holding it, name-like]):")
for name, rows in sets.items():
    up = [(f in r["yes"], *rest) for r in rows for f, *rest in r["hop"] if rest[0] >= 3.0]
    print(f"  {name}: {len(rows)} messages, the hop ran for {sum(bool(r['hop']) for r in rows)}, read {sum(len(r['hop']) for r in rows)}, gave {len(up)}")
    for y, s, q, b, w in sorted(up, key=lambda u: u[3])[:12]: print("    ", "right" if y else "wrong", s, q, b, w)
rules = {"all": lambda q, b, w: True}
for t in (.45, .50, .55, .60, .65): rules[f"bridge>={t}"] = lambda q, b, w, t=t: b >= t
for t in (.35, .40, .45, .50, .55): rules[f"message>={t}"] = lambda q, b, w, t=t: q >= t
for t in (.95, 1.0, 1.05, 1.1, 1.2): rules[f"sum>={t}"] = lambda q, b, w, t=t: q + b >= t
for d in (2, 3, 4, 5): rules[f"rarest word in <={d}"] = lambda q, b, w, d=d: bool(w) and w[0][0] <= d
rules["name-like word"] = lambda q, b, w: any(n for _, n in w)
rules["two words"] = lambda q, b, w: len(w) >= 2
for t in (1.0, 1.1): rules[f"name-like, or sum>={t}"] = lambda q, b, w, t=t: any(n for _, n in w) or q + b >= t
print("\nrule: for each set, messages the hop still runs for / facts read | right kept of those given, wrong kept of those given")
for rule, keep in rules.items():
    cells = []
    for name, rows in sets.items():
        kept = [[(f in r["yes"], s) for f, s, q, b, w in r["hop"] if keep(q, b, w)] for r in rows]; up = lambda right: sum(y == right and s >= 3.0 for k in kept for y, s in k)
        every = lambda right: sum((f in r["yes"]) == right and s >= 3.0 for r in rows for f, s, *_ in r["hop"])
        cells.append(f"{name} {sum(map(bool, kept)) / len(rows):.0%}/{sum(map(len, kept)) / len(rows):.1f} | {up(True)} of {every(True)}, {up(False)} of {every(False)}")
    print(f"{rule:26s}", "   ".join(cells))
