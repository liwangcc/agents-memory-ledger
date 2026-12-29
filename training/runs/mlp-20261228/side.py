"""Two versions side by side on the PICK half only, message by message. python side.py <name> <rule.json> <name> <rule.json>; LINE and MORE as for pick2.py. Writes side-bare.json: what nobody judged."""
import sys, json; a, ra, b, rb = sys.argv[1:5]; sys.argv = sys.argv[:1]
import numpy as np, pick2; from pick2 import *
def version(name, path):
    r = json.load(open(path)); r["far"] = tuple(r["far"]); h = Half(name, "pick"); d = h.tell(r); print(name, path); tellall(h, r); return h, r, d
ha, r1, da = version(a, ra); hb, r2, db = version(b, rb); ix = [hb.keys.index(k) for k in ha.keys]; assert ix == list(range(len(ix))); x = db - da; f = lambda v: "%+.0f (%+d..%+d)" % (v.sum(), *hb.span(v))
print("second over first: right", f(x[:, 0]), "| wrong", f(x[:, 1]), "| NET", f(x[:, 0] - x[:, 1]), "| messages with a right fact", f(x[:, 2]))
bare_ = {}
for h, r in ((ha, r1), (hb, r2)):
    o = ready(r); packs = h.packs(r)
    for i, k in enumerate(h.keys):
        for y in (h.short[i] if i in h.short else quick(packs[i], o)):
            if y not in h.rows[i][1]: bare_.setdefault("|".join(k), set()).add(y)
json.dump({k: sorted(v) for k, v in bare_.items()}, open("side-bare.json", "w")); print("judged by nobody:", sum(map(len, bare_.values())))
