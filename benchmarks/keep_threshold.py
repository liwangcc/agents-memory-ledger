"""python benchmarks/keep_threshold.py [--recall-race PATH] [--held-out]

judged_recall's KEEP, chosen on J-dev and checked once on J-H, from the recall-race archive of recall-lora's strict
scores (round2/scores_ft.json: the fine-tuned 0.6B, merged; the sidecar's unmerged path is within 0.5 of it). No GPU.
Without --held-out only J-dev is read: what a higher KEEP takes from targets and from noise. --held-out reads J-H
once: KEEP 0.03 against the KEEP in judged_recall.py, judged by the gates of docs/SAVING-SCOPE.md 9.1, and archives
the result. J-H was read while pointers went by cosine (the rule then, without CUDA); they now follow
judged_recall's strict rule, so the dev sweep's "lost" is no longer the figure of docs/SAVING-SCOPE.md 9.1.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/agents_memory_ledger/engine/semantic"))
import judged_recall as rule  # noqa: E402

OLD = 0.03  # KEEP before 2026-12-09
SWEEP = (0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30)
OUTPUT = Path(__file__).with_name("results") / "keep-threshold-J-H.json"
CAP, TAU = 7, 0.55


def rid(row):
    return "|".join(row[field] for field in ("set", "lang", "qid"))


def rows(race, group):
    """J-dev ("dev") or J-H ("test") as benchmarks/judge.py builds them, each candidate with its archived score."""
    sys.path.insert(0, str(race))
    import pack

    p = pack.load()
    labels = json.loads((race / "pack/labels.json").read_bytes())
    inventory = {rid(json.loads(x)) for f in (race / "vs-official/rows/kw").glob("*.jsonl")
                 for x in f.read_bytes().splitlines()}
    sources = {rid(r): r["sources"] for f in (race / "pack/base_rows").glob("*.jsonl")
               for r in map(json.loads, f.read_bytes().splitlines())}
    archive = json.loads((race / "round2/scores_ft.json").read_bytes())
    assert archive["rows"] == json.loads((race / "round2/scores.json").read_bytes())["rows"]
    scores, at, out = archive["scores"]["memory/ck"], 0, []
    for r in p.rows:
        key = rid(vars(r))
        keys = archive["rows"][key]
        strict = dict(zip(keys, scores[at:at + len(keys)]))
        at += len(keys)
        dev = r.set == "synthetic_zh" or (r.set == "household" and labels[key]["split"] == "dev")
        if key not in inventory or ("dev" if dev else "test") != group:
            continue
        s = p.stores[r.store]
        cosine = s.vec["ct"] @ r.qvec
        ranks = {s.keys[j]: n for n, j in enumerate(np.argsort(-cosine))}
        ask = bool(r.worth_asking and not r.greeting)
        docs = [dict(fact_id=k, cos=float(cosine[s.keys.index(k)]), rank=ranks[k], strict=strict[k],
                     words="words" in sources[key].get(str(s.fact_id[k]), []),
                     addable=k not in r.names_refuse and s.recallable[k])
                for k in keys if k in r.base or (ask and ranks[k] < 10)]
        out.append(dict(key=key, base=r.base, ask=ask, targets=labels[key]["targets"], docs=docs))
    assert at == len(scores)
    assert (len(out), sum(bool(r["targets"]) for r in out)) == {"dev": (258, 135), "test": (360, 165)}[group]
    return out


def shown(rs, keep):
    """{row: (fact ids shown in full, fact ids listed as pointers)} at *keep*."""
    rule.KEEP, before = keep, rule.KEEP
    try:
        return {r["key"]: rule.decide([dict(d) for d in r["docs"]], r["base"],
                                      {d["fact_id"] for d in r["docs"] if d["words"]}, r["ask"], TAU, CAP,
                                      {d["fact_id"] for d in r["docs"] if d["addable"]}.__contains__)
                for r in rs}
    finally:
        rule.KEEP = before


def metrics(rs, out):
    ans, empty = [r for r in rs if r["targets"]], [r for r in rs if not r["targets"]]
    full = {k: v[0] for k, v in out.items()}
    return dict(hit5=sum(bool(set(full[r["key"]][:5]) & set(r["targets"])) for r in ans),
                targets_in_full=sum(len(set(full[r["key"]]) & set(r["targets"])) for r in ans),
                wrong_full_answerable=sum(len(set(full[r["key"]]) - set(r["targets"])) for r in ans),
                noise_rows=sum(bool(full[r["key"]]) for r in empty))


def lost(rs, old, new):
    """Targets in full under *old* that *new* neither shows nor lists."""
    return sum(1 for r in rs for k in set(old[r["key"]][0]) & set(r["targets"])
               if k not in new[r["key"]][0] and k not in new[r["key"]][1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recall-race", type=Path, default=ROOT.parent / "hermes-optimization/memory/recall-race")
    parser.add_argument("--held-out", action="store_true", help="read J-H once and archive the result")
    args = parser.parse_args()
    if not args.held_out:
        dev = rows(args.recall_race, "dev")
        base = shown(dev, OLD)
        for keep in SWEEP:
            out = shown(dev, keep)
            print(dict(keep=keep, **metrics(dev, out), lost=lost(dev, base, out)))
        return
    if OUTPUT.exists():
        parser.error(f"J-H was already read: {OUTPUT}")
    test = rows(args.recall_race, "test")
    arms = {OLD: shown(test, OLD), rule.KEEP: shown(test, rule.KEEP)}
    old, new = metrics(test, arms[OLD]), metrics(test, arms[rule.KEEP])
    gone = lost(test, arms[OLD], arms[rule.KEEP])
    passed = dict(hit5=new["hit5"] >= old["hit5"] - 5, lost=gone <= 1,
                  wrong_full_answerable=new["wrong_full_answerable"] <= 0.7 * old["wrong_full_answerable"],
                  noise_rows=new["noise_rows"] <= 0.7 * old["noise_rows"])
    report = dict(test="J-H", scores="recall-race round2/scores_ft.json", old_keep=OLD, keep=rule.KEEP, add=rule.ADD,
                  old=old, new=dict(new, lost=gone), passed=passed, all_passed=all(passed.values()))
    with OUTPUT.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
