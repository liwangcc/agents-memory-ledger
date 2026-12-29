"""Pairs without a label, to be read as the shipped adapter reads them (fit_hard.py): what the product had it read for the messages trained on and nobody labelled or mix_hard.py left out,
and old pairs that are not in the mix.
    python hold_only.py <plan.json of mix_hard.py> <mix.jsonl> <how many> <out.jsonl>        no card; base_scores.py then writes "was" beside the old ones
A quarter of the messages' own readings that come out over -4, where the product decides; the rest by lot. None is of a bank that is not trained on."""
import json, os, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "push-context-20261224", HERE.parents[1] / "recall", *(Path(x) for x in filter(None, os.environ.get("ALSO", "").split(os.pathsep)))): sys.path.insert(0, str(p))
from mix_hard import doc
from replay import load


def main(plan, mix, most, out):
    plan = json.loads(Path(plan).read_text(encoding="utf-8")); root, most, rng = Path(plan["root"]), int(most), random.Random(20261226)
    have = {(r["q"], r["doc"]) for r in map(json.loads, Path(mix).read_text(encoding="utf-8").splitlines())}; read, old = {}, []
    for path, name, records, banks, _ in plan["sets"]:
        facts = {s["store"]: s["facts"] for s in json.loads((root / path).read_text(encoding="utf-8"))[name]}
        for rec in records:
            for r in load(str(root / rec)).values():
                if r["store"][-2:] in banks and not r["degraded"] and r["id"] not in plan["out"]:
                    for _, q, f, *_, s, _ in r["reads"]: read.setdefault((q, doc(facts[r["store"]][f])), (s, name))
    new = [(k, v) for k, v in read.items() if k not in have]; near = [x for x in new if x[1][0] > -4]; rest = [x for x in new if x[1][0] <= -4]; rng.shuffle(near); rng.shuffle(rest); near = near[:most // 8]; new = near + rest[:most // 2 - len(near)]
    for r in json.loads(Path(plan["old"]).read_text(encoding="utf-8")):
        if not r["key"].startswith("new-20261218/") and (r["q"], r["doc"]) not in have: old.append(r)
    by = {}; [by.setdefault("lib" if r["key"].startswith("lib") else r["key"].split("/")[0], []).append(r) for r in old]; each = most // 2 // len(by); old = [r for some in by.values() for r in rng.sample(some, min(each, len(some)))]
    rows = [dict(q=q, doc=d, y=None, ask=f"hold|{q}", group=f"hold/{q}", new=True, channel="hold", set=name, was=s) for (q, d), (s, name) in new] + [dict(q=r["q"], doc=r["doc"], y=None, ask=f"hold|{r['q']}", group=f"hold/{r['q']}", new=False, channel="hold", set="old") for r in old]
    Path(out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n"); print(len(new), "readings of the product,", len(near), "of them over -4;", len(old), "old pairs", {k: len(v) for k, v in by.items()})


if __name__ == "__main__": main(*sys.argv[1:])
