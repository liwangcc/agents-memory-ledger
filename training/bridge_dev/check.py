"""CPU-only integrity checks and post hoc fixed-prefix diagnostics."""
from pathlib import Path
from collections import Counter
import json
import sys
from cases import SCENES, build, metadata
from report import report


def checks(folder):
    assert report(folder) == json.loads((folder/"summary.json").read_bytes())
    test = {str(i): "2025-05-01 " + s for i, s in enumerate([
        "Ada: I build boats.", "Ada: I go by Luz.", "Ada: I sail.",
        "Sam: My nickname is Luz.", "Sam: I swim.", "Ada: I drive."])}
    assert metadata(test) == {"0": [], "1": [], "2": ["Luz"], "3": [], "4": [], "5": []}
    assert metadata({"single": test["2"]}) == {"single": []}
    counts = {}
    for arm in "ABCDV":
        curve = {}
        for k in range(1, 6):
            c = Counter()
            for n, scene in enumerate(SCENES):
                texts, queries = build(scene)
                assert len(set(texts.values())) == len(texts)
                bank = json.loads((folder/f"{n}-{arm}.json").read_bytes())
                for q, row in zip(queries, bank["rows"], strict=True):
                    shown, refs = row["final"][:k], set(q["refs"])
                    assert refs <= texts.keys()
                    found = refs.intersection(shown)
                    c.update(hit=int(bool(found)), full=int(bool(refs) and found == refs),
                             extra=len(shown)-len(found), found=len(found),
                             tokens=sum(bank["sizes"][key] for key in shown),
                             empty_fp=int(not refs and bool(shown)),
                             empty_bodies=0 if refs else len(shown))
            curve[str(k)] = dict(c)
        counts[arm] = curve
    return counts


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    counts = checks(folder)
    path = folder/"prefix.json"
    if path.exists():
        assert json.loads(path.read_bytes()) == counts
    else:
        with path.open("x", encoding="utf8") as out:
            json.dump(counts, out, indent=2)
    for arm, curve in counts.items():
        print(arm, [(v["hit"], v["full"], v["extra"], v["tokens"]) for v in curve.values()])
    print("CHECKED")
