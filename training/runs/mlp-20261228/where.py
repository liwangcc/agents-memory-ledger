"""Where the picked version still goes wrong on the PICK half: needed facts it does not give, by how they were read, and wrong ones it gives, by the channel that reads highest."""
import sys, json; sys.argv = sys.argv[:1]
import pick2; from pick2 import *
r = json.load(open("rule-mlp-line.json")); r["far"] = tuple(r["far"]); h = Half("mlp-e2", "pick"); o = ready(r); packs = h.packs(r); rec = records("mlp-e2", KNOTS); e0 = records("e0"); out = collections.Counter(); wrong = collections.Counter(); tot = collections.Counter()
for i, k in enumerate(h.keys):
    m = M[k][0]; v = h.rows[i][1]; g = set(h.short[i] if i in h.short else quick(packs[i], o)); g0 = set(rp.given(e0[k], acts=True)); size_ = size(m["text"]); band = "to 60" if size_ <= 60 else "61-200" if size_ <= 200 else "201-600" if size_ <= 600 else "over 600"; grp = "LoCoMo" if k[0] in LOCOMO else "other"
    best = {}
    for y in rec[k]["reads"]:
        if y[6] is not None and y[6] > best.get(y[2], (-99, ""))[0]: best[y[2]] = (y[6], y[0])
    for f, x in v.items():
        if x > 0:
            tot[grp, band] += 1
            if f not in g: s = best.get(f); out[grp, band, "never read" if s is None else "read under -4" if s[0] < -4 else "-4 to -1.5" if s[0] < -1.5 else "-1.5 to 0.5" if s[0] < .5 else "over 0.5"] += 1
    for f in g:
        if v.get(f, 0) < 0: wrong[grp, band, "also main" if f in g0 else "new", "whole" if best.get(f, (0, "?"))[1] == "whole" else best.get(f, (0, "?"))[1]] += 1
for g in ("LoCoMo", "other"):
    for b in ("to 60", "61-200", "201-600", "over 600"):
        print(g, b, "needed", tot[g, b], "| missed", {k[2]: n for k, n in sorted(out.items()) if k[:2] == (g, b)}, "| wrong", {" ".join(k[2:]): n for k, n in sorted(wrong.items()) if k[:2] == (g, b)})
