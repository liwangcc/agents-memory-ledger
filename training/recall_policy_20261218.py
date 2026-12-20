"""Development-only selection and reporting. No holdout or public fixture imports."""
from collections import Counter
from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

from scenario_keywords import ROOT, SOURCE, load, require, save
from v4_data import file_sha

sys.path.insert(0, str(SOURCE / "engine/semantic"))
import judged_recall as rule

OUT = ROOT / "results/recall-candidates-20261218"
PROFILES = ("standard", "instinct-2b-int8", "instinct-2b-bf16")
RUNS = ROOT / "training/runs"
RUN = {"standard": "judge-q3r-0.6b-20261218-1",
       "instinct-2b-int8": "judge-instinct-2b-20261218-1",
       "instinct-2b-bf16": "judge-instinct-2b-20261218-1"}
JFILE = ROOT / "benchmarks/results/scenario-v1/b1/jdev.json"
SFILE = ROOT / "training/recall/scenario-v1/b2/features.json"
DEV_HASH = {"J": "28ce96426e1c66564d037ef559a3dbbc902f4ec4ca969d9df52351f838d5ae1b",
            "S": "a3ce251d6ce127ddf3c71a37a4b6de68e25168b0ffd49a66f8cb95fa7a252118"}
GRID = (.001, .002, .005, .01, .015, .02, .025, .03, .04, .05, .06, .07, .08, .09,
        .10, .12, .14, .16, .18, .20, .22, .25, .28, .30, .35, .40, .45, .50, .55,
        .60, .65, .70, .75, .80, .85, .90, .95, .98, .99)
FIELDS = ("hit", "found", "multi_all")


def dev_rows():
    require(file_sha(JFILE) == DEV_HASH["J"] and file_sha(SFILE) == DEV_HASH["S"], "dev drift")
    j, s = load(JFILE), load(SFILE)["features"]
    require(len(j) == 258 and all(x["group"] == "dev" for x in j) and len(s) == 88, "not development")
    require([sum(len(x["docs"]) for x in rows) for rows in (j, s)] == [2521, 286], "dev pairs changed")
    return {"J": j, "S": s}


def pair_summary(path):
    items = load(path)["scores"]
    require(len(items) == len({r["id"] for r in items}) == 3339, "wrong internal inventory")
    parts = {}
    for name, prefix in (("all", ""), ("history", "lib_"), ("task", "task-v2/"),
                         ("scene", "scenario-v1/"), ("added", "new-20261218/")):
        rows = [x for x in items if x["id"].startswith(prefix)]
        losses = []
        for r in rows:
            z = r["value"] * (1 - 2*r["y"])
            losses.append(max(z, 0) + math.log1p(math.exp(-abs(z))))
        parts[name] = dict(n=len(rows), loss=statistics.fmean(losses), yes=sum(x["y"] for x in rows),
                           missed=sum(x["y"] and x["value"] < 0 for x in rows),
                           wrong=sum(not x["y"] and x["value"] >= 0 for x in rows))
    require([v["n"] for v in parts.values()] == [3339, 2592, 340, 286, 121], "internal split drift")
    return parts


def select_epoch(profile):
    folder = RUNS / RUN[profile]
    meta = load(folder / "manifest.json")
    require(meta["status"] == "awaiting_selection" and meta["optimizer_steps"] == 5712, "run not verified")
    dev = folder / "dev.json"
    require(file_sha(dev) == meta["dev_sha256"] and load(dev)["epochs"] == meta["checkpoints"], "dev drift")
    epochs = []
    for i, rec in enumerate(meta["checkpoints"], 1):
        ep = folder / f"epoch-{i}"
        require(rec["epoch"] == i and rec["consistency"]["max_absolute_difference"] <= .001, "replay")
        for name, digest in rec["files"].items():
            require(file_sha(ep / name) == digest, "checkpoint drift")
        stats = pair_summary(ep / "internal.json")
        require(abs(stats["all"]["loss"] - rec["metrics"]["log_loss"]) < 1e-10, "loss drift")
        epochs.append(dict(epoch=i, stats=stats, files=rec["files"]))
    require(len(epochs) == 3, "missing epoch")
    best = min(epochs, key=lambda x: (x["stats"]["all"]["loss"], x["epoch"]))
    return dict(run=folder.name, epoch=best["epoch"], epochs=epochs, dev_sha256=file_sha(dev),
                manifest_sha256=file_sha(folder / "manifest.json"))


@contextmanager
def threshold(value):
    """Temporary sweep in one offline process. Leave service constants alone."""
    with patch.object(rule, "ADD", value), patch.object(rule, "KEEP", value):
        yield


def decide(row, scores, *, profile=None):
    words, allowed, facts = set(), set(), []
    require(len(scores) == len(row["docs"]) and all(math.isfinite(x) for x in scores), "invalid gaps")
    for d, score in zip(row["docs"], scores, strict=True):
        key = d["key"]
        if d["words"]:
            words.add(key)
        if d["addable"]:
            allowed.add(key)
        facts.append(dict(fact_id=key, cos=d["cos"], rank=d["rank"], strict=score))
    extra = {} if profile is None else {"judge_profile": profile}
    return rule.decide(facts, row["base"], words, row["ask"], .55, 7, allowed.__contains__, **extra)


def count(row, full, ptr=()):
    targets, ok, selected = set(row["targets"]), set(row.get("ok", [])), set(full[:5])
    unexpected = set(full) - targets - ok
    return Counter(rows=1, positive=int(bool(targets)), multi=int(len(targets) > 1), targets=len(targets),
                   hit=int(bool(targets & selected)), found=len(targets & selected),
                   multi_all=int(len(targets) > 1 and targets <= selected), all=int(bool(targets) and targets <= selected),
                   exact=int(targets <= selected and not unexpected), wrong=len(unexpected),
                   noise_rows=int(not targets and bool(unexpected)), bodies=len(full),
                   wrong_pointers=len(set(ptr) - targets - ok))


def metrics(rows, scores, value):
    counts = Counter()
    with threshold(value):
        for row in rows:
            counts.update(count(row, *decide(row, scores[row["key"]])))
    return dict(counts)


def sweep(groups, scores):
    return [dict(threshold=v, **{g: metrics(rows, scores[g], v) for g, rows in groups.items()}) for v in GRID]


def choose(curve, baseline):
    # Compare to the archived standard's budgets on the same (possibly folded) rows.
    def released(r):
        return all(r[g]["wrong"] <= baseline[g]["wrong"] for g in "JS") and (
            r["J"]["noise_rows"] <= baseline["J"]["noise_rows"])

    def recall(r):
        return sum(.4 * r[g]["hit"] / max(1, r[g]["positive"]) +
                   .35 * r[g]["found"] / max(1, r[g]["targets"]) +
                   .25 * r[g]["multi_all"] / max(1, r[g]["multi"]) for g in "JS") / 2

    def noise(r):
        return (sum(r[g]["wrong"] for g in "JS"), sum(r[g]["noise_rows"] for g in "JS"),
                sum(r[g]["wrong_pointers"] for g in "JS"))

    def order(r):
        return (-recall(r), *noise(r), abs(r["threshold"] - .2), r["threshold"])

    feasible = [r for r in curve if released(r)]
    preserved = [r for r in curve if all(r[g][k] >= baseline[g][k] for g in "JS" for k in FIELDS)]
    matched = [r for r in preserved if released(r)]
    # Never silently discard a profile or a fold. A budget violation is diagnostic only.
    def excess(r):
        return (sum(max(0, r[g]["wrong"] - baseline[g]["wrong"]) for g in "JS") +
                max(0, r["J"]["noise_rows"] - baseline["J"]["noise_rows"]), *order(r))

    budget = min(matched or feasible, key=order) if feasible else min(curve, key=excess)
    quiet = min(matched, key=lambda r: (*noise(r), *order(r))) if matched else None
    # When a perfect S hit count cannot coexist with the J noise limit, also consider
    # pooled recall floors. Allow at most one lost hit per suite and report the misses.
    pooled = [r for r in curve if all(r[g]["hit"] >= baseline[g]["hit"] - 1 for g in "JS")
              and all(sum(r[g][k] for g in "JS") >= sum(baseline[g][k] for g in "JS") for k in FIELDS)
              and noise(r)[0] <= noise(baseline)[0]]
    balanced = min(pooled, key=lambda r: (*noise(r), *order(r))) if pooled else None
    primary = budget if matched or not balanced else balanced
    # If strict non-regression and the noise ceilings conflict, preserve both ends for reporting.
    high = min(preserved, key=lambda r: (*noise(r), *order(r))) if preserved else None
    return dict(primary=primary, budget=budget, quiet=quiet, recall_floor=high, matched=bool(matched),
                within_budget=released(primary), original=next(
        r for r in curve if r["threshold"] == .2))


def archived(groups):
    scene = SFILE.parent / "live-4060.json"
    require(file_sha(scene) == "418ae093b3b1f4f9e32c2d9de5675047d757033d2cb9a3170d8b9f7b61db3809", "budget drift")
    old = load(scene)["scores"]
    scores = {"J": {r["key"]: [d["A"] for d in r["docs"]] for r in groups["J"]},
              "S": {r["key"]: [old[r["key"]][d["key"]] for d in r["docs"]] for r in groups["S"]}}
    return {g: metrics(rows, scores[g], .2) for g, rows in groups.items()}


def fold(group, key):
    if group == "J":
        collection, _, question = key.split("|")
        unit = collection + "/" + question
    else:
        unit = key.split("/")[0]
    return int(hashlib.sha256(unit.encode()).hexdigest(), 16) % 5


def calibrate(groups, scores):
    baseline = archived(groups)
    require((baseline["J"]["hit"], baseline["J"]["wrong"], baseline["J"]["noise_rows"],
             baseline["S"]["wrong"]) == (119, 25, 10, 72), "unexpected budget")
    curve = sweep(groups, scores)
    chosen = choose(curve, baseline)
    held = {g: Counter() for g in groups}
    folds = []
    for i in range(5):
        fit = {g: [r for r in rows if fold(g, r["key"]) != i] for g, rows in groups.items()}
        test = {g: [r for r in rows if fold(g, r["key"]) == i] for g, rows in groups.items()}
        cut = choose(sweep(fit, scores), archived(fit))["primary"]["threshold"]
        folds.append(cut)
        for g in groups:
            held[g].update(metrics(test[g], scores[g], cut))
    return dict(baseline=baseline, curve=curve, **chosen, grouped_cv=dict(thresholds=folds, held=held))
