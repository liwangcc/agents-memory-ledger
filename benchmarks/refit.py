"""python benchmarks/refit.py BASE ADAPTER [--recall-race PATH]
python benchmarks/refit.py --check [--recall-race PATH]

Refits judged_recall's three coefficients and bias for another judge, the way round2/finetune_formal.py did for
the fine-tuned 0.6B: a logistic regression (C=1) over every scored candidate of the J-dev rows. ADD and KEEP stay.
The constants are written to results/refit-J-dev.json before J-H and J-T are scored, and a candidate is judged once.
--check refits the two archived score files and must return round2/model.json and model_ft.json.
"""

import argparse
from datetime import datetime
import gc
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent))
import judge

rule = judge.rule


def pool(race, archive="scores.json"):
    """J-dev as round2/combine.py fitted on it: every scored candidate of a row, not only those decide() may show."""
    sys.path.insert(0, str(race))
    import pack

    p = pack.load()
    labels = judge.load(race / "pack/labels.json")
    kw = {
        judge.rid(json.loads(x))
        for f in (race / "vs-official/rows/kw").glob("*.jsonl")
        for x in f.read_bytes().splitlines()
    }
    sources = {
        judge.rid(r): r["sources"]
        for f in (race / "pack/base_rows").glob("*.jsonl")
        for r in map(json.loads, f.read_bytes().splitlines())
    }
    raw = judge.load(race / "round2" / archive)
    archived, at, rows = raw["scores"]["memory/ck"], 0, []
    for r in p.rows:
        key = judge.rid(vars(r))
        keys = raw["rows"][key]
        if key in kw and (r.set == "synthetic_zh" or (r.set == "household" and labels[key]["split"] == "dev")):
            s = p.stores[r.store]
            top = s.keys[int(np.argsort(-(s.vec["ct"] @ r.qvec))[0])]
            fact = {f["key"]: f for f in s.facts}
            docs = [
                dict(
                    doc=f["content"] + ("\nKeywords: " + ", ".join(f["keywords"]) if f["keywords"] else ""),
                    words="words" in sources[key].get(str(s.fact_id[f["key"]]), []),
                    top1=f["key"] == top,
                    y=f["key"] in labels[key]["targets"],
                    archived=archived[at + i],
                )
                for i, f in enumerate(map(fact.__getitem__, keys))
            ]
            rows.append(dict(q=r.q, docs=docs))
        at += len(keys)
    return rows


def fit(rows, strict):
    """[strict, words, closest, bias] from one judge logit per candidate, rows in order."""
    docs = [d for r in rows for d in r["docs"]]
    y = [d["y"] for d in docs]
    assert (len(y), sum(y)) == (2713, 156), (len(y), sum(y))
    X = np.array([[j, d["words"], d["top1"]] for j, d in zip(strict, docs, strict=True)], float)
    m = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
    return [round(float(v), 4) for v in (*m.coef_[0], m.intercept_[0])]


def check(race):
    for archive, frozen in (("scores.json", "model.json"), ("scores_ft.json", "model_ft.json")):
        rows = pool(race, archive)
        got, want = fit(rows, [d["archived"] for r in rows for d in r["docs"]]), judge.load(race / "round2" / frozen)
        assert got == [*want["coef"], want["intercept"]], (frozen, got, want)
        if frozen == "model.json":  # the constants the product runs on
            assert got == [rule._STRICT, rule._WORDS, rule._CLOSEST, rule._BIAS]
        print(frozen, got, "reproduced")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, nargs="?")
    parser.add_argument("adapter", type=Path, nargs="?")
    race = judge.ROOT.parent / "hermes-optimization/memory/recall-race"
    parser.add_argument("--recall-race", type=Path, default=race)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        return check(args.recall_race)
    import torch

    results = args.adapter / "results"
    if list(results.glob("J-H-refit-*.json")):
        sys.exit(f"{args.adapter.name} was already judged with refitted constants")
    old = [rule._STRICT, rule._WORDS, rule._CLOSEST, rule._BIAS]
    frozen = results / "refit-J-dev.json"
    if not frozen.exists():
        rows = pool(args.recall_race)
        read = judge.scorer(args.base, args.adapter)
        strict = [s for r in rows for s in read(r["q"], [d["doc"] for d in r["docs"]])]
        del read
        gc.collect()
        torch.cuda.empty_cache()
        note = dict(
            run=args.adapter.name,
            refit=fit(rows, strict),
            original=old,
            order=["strict", "words", "closest", "bias"],
            add=rule.ADD,
            keep=rule.KEEP,
            fitted_on="J-dev, 2713 pairs, 156 targets; LogisticRegression(C=1.0), as round2/finetune_formal.py",
            adapter_sha256=hashlib.sha256((args.adapter / "adapter_model.safetensors").read_bytes()).hexdigest(),
        )
        with frozen.open("x", encoding="utf-8") as f:  # before J-H and J-T are scored
            json.dump(note, f, ensure_ascii=False, indent=2)
            f.write("\n")
    new = judge.load(frozen)["refit"]
    print("constants", dict(original=old, refit=new), flush=True)
    cases, _ = judge.cases(args.recall_race)
    arms = {}
    for name, constants in (("original", old), ("refit", new)):
        rule._STRICT, rule._WORDS, rule._CLOSEST, rule._BIAS = constants
        arms[name] = judge.evaluate(args.base, args.adapter, cases)
    rule._STRICT, rule._WORDS, rule._CLOSEST, rule._BIAS = old
    for code, group in (("J-H", "test"), ("J-T", "tasks"), ("J-dev", "dev")):
        report = {name: arm[group] for name, arm in arms.items()}
        report.update(
            test=code,
            run=args.adapter.name,
            constants=dict(original=old, refit=new, add=rule.ADD, keep=rule.KEEP),
            device=torch.cuda.get_device_name(),
            versions=judge.train.versions(),
            judge="N=10; judged_recall.decide with each set of constants; full text",
        )
        with (results / f"{code}-refit-{datetime.now():%Y%m%d-%H%M%S}.json").open("x", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(code, {name: arm[group] for name, arm in arms.items()}, flush=True)


if __name__ == "__main__":
    main()
