"""One word, the product before and after: python words.py <short.py's out before> <after> ...   counts only; a fact the writer marked maybe counts neither way"""
import json, random, sys
from pathlib import Path


def ci(d): rng = random.Random(0); s = sorted(sum(rng.choices(d, k=len(d))) for _ in range(2000)); return f"({s[50]:+d} to {s[-51]:+d})"


load = lambda p: {w["id"]: w for w in map(json.loads, Path(p).read_text(encoding="utf-8").splitlines())}
for a, b in zip(sys.argv[1::2], sys.argv[2::2]):
    a, b, name = load(a), load(b), Path(b).stem; tell = lambda w: (bool(set(w["shown"]) & set(w["right"])), len(set(w["shown"]) & set(w["right"])), len(set(w["shown"]) - set(w["right"]) - set(w["maybe"])))
    for part, keep in (("with an answer", lambda w: w["right"]), ("without one", lambda w: not w["right"])):
        ids = [i for i in a if keep(a[i])]; x, y = [tell(a[i]) for i in ids], [tell(b[i]) for i in ids]; d = [[int(q[k]) - int(p[k]) for p, q in zip(x, y)] for k in range(3)]
        print(f"{name}, {len(ids)} words {part}: hit {sum(p[0] for p in x)} -> {sum(q[0] for q in y)}, right facts {sum(p[1] for p in x)} -> {sum(q[1] for q in y)} {ci(d[1])}, others {sum(p[2] for p in x)} -> {sum(q[2] for q in y)} {ci(d[2])}")
