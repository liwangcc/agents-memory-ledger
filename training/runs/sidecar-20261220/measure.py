"""Summarize offline d20 calibration and the current product's end-to-end runs. Windows repository venv."""
import json
from pathlib import Path
import re
import sys

from bench import HERE, OUT, WORK, percentiles
from pipe import golds, load, save
from lab import cut, judge, order, pool, ranks, total


def tally(suite, gold, scores, gap, floor, ids):
    def given(k):
        v = scores[k]
        return [i for i in cut(order(v, v), v, "gap", gap) if floor is None or v[i] >= floor]

    return dict(**total([judge(suite, gold[q], given(q)) for q in ids if gold[q]["targets"]]),
                rest_bodies=sum(len(given(q)) for q in ids if not gold[q]["targets"]))


def floors(suite, scores, gap):
    gold = golds()[suite]
    assert set(scores) == set(gold)
    return [dict(floor=f, **tally(suite, gold, scores, gap, f, gold)) for f in (-1.5, -2.5, None)]


def select(compare):
    return next(r["floor"] for r in compare["locomo"]
                if all(next(x for x in suite if x["floor"] == r["floor"])["hit"] == suite[-1]["hit"]
                       for suite in compare.values()))


def calibrate():
    rows = [json.loads(line) for line in (WORK / "int8.jsonl").read_bytes().splitlines()]
    scores = {r["q"]: r["scores"] for r in rows}
    assert len(scores) == len(rows) == 2088
    for suite in ("locomo", "lme"):
        for k, r in ranks(suite).items():
            assert set(scores[k]) == set(pool(r, 20, 20))
    gold = golds()["locomo"]
    dev, test = [[q for q, g in gold.items() if g["targets"] and (int(g["conv"]) < 5) == half] for half in (True, False)]
    curve = [dict(gap=g, **tally("locomo", gold, scores, g, None, dev)) for g in [x/2 for x in range(1, 33)] + [99]]
    gap = next(r["gap"] for r in curve if r["hit"] >= .99*curve[-1]["hit"])
    check = {suite: floors(suite, {k: scores[k] for k in g}, gap) for suite, g in golds().items()}
    test_rows = [dict(gap=g, **tally("locomo", gold, scores, g, None, test)) for g in (gap, 99)]
    result = dict(dev=curve, test=test_rows, floors=check, gap=gap, floor=select(check))
    save(OUT / "calibrate.json", result)
    print(gap, result["floor"], test_rows, check)


def end_to_end(group, suite):
    rows = {}
    for file in sorted((WORK / group).glob(suite + "-*.json")):
        data = load(file)
        assert not (rows.keys() & data.keys())
        rows.update(data)
    gold = golds()[suite]
    assert set(rows) == set(gold)
    judged = [judge(suite, g, rows[q]["shown"][:5]) for q, g in gold.items() if g["targets"]]
    body = [len(rows[q]["shown"]) for q, g in gold.items() if not g["targets"]]
    result = dict(**total(judged), rest_bodies=sum(body), rest_answered=sum(map(bool, body)),
                  ms=percentiles([row["ms"] for row in rows.values()]),
                  read=round(sum(len(r["read"]) for r in rows.values()) / len(rows), 2),
                  pool=round(sum(r["pool"] for r in rows.values()) / len(rows), 2))
    if group == "int8":
        scores = {k: dict(r["read"]) for k, r in rows.items()}
        calibration = load(OUT / "calibrate.json")
        result["floors"] = floors(suite, scores, calibration["gap"])
    print(group, suite, result)
    save(OUT / f"{group}-{suite}.json", result)


def languages():
    data = load(HERE.parents[2] / "benchmarks/results/scenario-v1/b1/jdev.json")
    scored = load(WORK / "hs-language.json")
    report = {}
    for lang in ("zh", "ru", "en"):
        group = [r for r in data if r["docs"] and lang == ("zh" if re.search("[一-鿿]", r["q"]) else
                                                            "ru" if re.search("[Ѐ-ӿ]", r["q"]) else "en")]
        rows = []
        for r in group:
            scores = dict(zip((d["key"] for d in r["docs"]), scored[r["key"]], strict=True))
            ranked, wanted = order(scores, scores), set(r["targets"])
            shown = set(cut(ranked, scores, "gap", 6.0))
            rows.append(dict(yes=bool(wanted), hit=bool(shown & wanted), found=len(shown & wanted),
                             targets=len(wanted), noise=len(shown - wanted), top5=len(set(ranked[:5]) & wanted),
                             top20=len(set(ranked[:20]) & wanted)))
        report[lang] = dict(n=len(rows), **{k: sum(r[k] for r in rows) for k in rows[0]})
    print(report)
    save(OUT / "languages.json", report)


if __name__ == "__main__":
    if sys.argv[1] == "calibrate":
        calibrate()
    elif sys.argv[1] == "languages":
        languages()
    else:
        end_to_end(*sys.argv[1:])
