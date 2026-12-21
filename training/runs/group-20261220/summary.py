"""CPU-only replay of frozen scores. No model loading or calibration of display thresholds."""
import argparse
import math
from statistics import median
import sys

from choose import HERE, ROOT, OUT, FROZEN, PICK, PLAN, RUNS, load, record, sha
import evaluate_20261218 as ev
from recall_policy_20261218 import dev_rows, OUT as OLD, require

sys.path[:0] = [str(HERE.parent / x) for x in ("rerank-cross-20261219", "pipeline-20261219")]
import common
import metrics as m
from lab import cut

LOCK = "b6070d87daec7aa43a1fd26650aadfa97457a1318daa83a01e5365ffa64faf76"
PROFILES = ("bf16", "int8")


def validate():
    require(sha(FROZEN) == LOCK, "frozen result")
    frozen = load(FROZEN)
    require(sha(PLAN) == frozen["plan"] and sha(PICK) == frozen["selection"] and
            load(PICK)["winner"] == frozen["winner"], "selection drift")
    for p, digest in load(PLAN)["hashes"].items():
        require(sha(ROOT / p) == digest, p)
    for p, digest in frozen["scripts"].items():
        require(sha(HERE / p) == digest, p)
    for name, profile in frozen["profiles"].items():
        path = OUT / f"calibration-{name}.json"
        require(sha(path) == profile["calibration_sha256"] and
                load(path)["cuts"] == profile["cuts"], "calibration drift")
    return frozen


def gap_stats(gold, pool, scores):
    """study.calibrate grid and split. The denominator belongs to each profile separately."""
    ids = sorted(k for k, g in gold.items() if g["targets"])
    require({gold[k]["conv"] for k in ids} == set(map(str, range(10))), "conversation labels")
    halves = [[k for k in ids if (int(gold[k]["conv"]) < 5) == first] for first in (True, False)]
    ranked = {q: m.order(pool[q], scores[q])[:5] for q in ids}
    lookup = {q: dict(zip(pool[q], scores[q], strict=True)) for q in ids}

    def tally(group, gap=None):
        return m.total([m.judge("locomo", gold[q], ranked[q] if gap is None else
                                cut(ranked[q], lookup[q], "gap", gap)) for q in group])

    dev, test = map(tally, halves)
    for i in range(1, 33):
        gap = i / 2
        kept = tally(halves[0], gap)
        if kept["hit5"] >= .99 * dev["hit5"]:
            break
    hold = tally(halves[1], gap)
    return dict(gap=gap, dev_five=dev, dev=kept, test_five=test, test=hold,
                fraction=hold["extra"] / test["extra"], attained=kept["hit5"] >= .99 * dev["hit5"])


def ranking(stage, gold, profiles):
    path = common.OUT / f"pools/{stage}.json"
    pools = load(path)
    pools = pools.get("pools", pools)
    if stage == "fixed":
        require(sha(path) == load(common.PLAN)["inputs"]["fixed_pool_sha256"], "fixed pool")
    ref = m.scores(stage, "i2b-base")
    require(ref["status"] == "complete" and ref["group"] == "i2b-base" and ref["stage"] == stage, "base")
    scores = {"base": ref["scores"]}
    for name in profiles:
        raw = load(OUT / f"{name}-{stage}.json")
        require(raw["frozen"] == LOCK and raw["protocol"] == sha(common.PLAN), "protocol drift")
        scores[name] = raw["scores"]
    report, changes = {}, {}
    for suite in common.SUITES:
        g, pool = gold[suite], pools[suite]
        ids = sorted(q for q in g if g[q]["targets"])
        require(len(ids) == m.EXPECTED[suite]["labelled"] and pool.keys() == g.keys(), suite)
        rows, changes[suite] = {}, {}
        for name, raw in scores.items():
            s = raw[suite]
            require(s.keys() == g.keys() and all(len(s[q]) == len(pool[q]) > 0 and
                    all(map(math.isfinite, s[q])) for q in g), f"{name} {suite} coverage")
            judged = {q: m.judge(suite, g[q], m.order(pool[q], s[q])) for q in ids}
            row = rows[name] = dict(total=m.total(list(judged.values())))
            if suite == "lme":
                row["top"] = m.auroc([max(s[q]) for q in ids], [max(s[q]) for q in g if g[q]["abstain"]])
            else:
                row["ties"] = m.tie_bounds(suite, g, pool, s, ids)
                row["median_max"] = {
                    label: median(max(s[q]) for q in ids if bool(set(pool[q]) & g[q]["targets"]) == inside)
                    for label, inside in (("in_pool", True), ("missing", False))}
                if stage == "wide":
                    row["gap"] = gap_stats(g, pool, s)
            if name == "base":
                baseline = judged
                continue
            row["vs_base"] = m.paired(judged, baseline, ids)
            if suite == "locomo":
                row["net_by_conversation"] = {
                    k: [sum(judged[q][k] - baseline[q][k] for q in ids if g[q]["conv"] == str(i))
                        for i in range(10)] for k in ("hit1", "hit5")}
            for key in ("hit1", "hit5", "full"):
                pair = row["vs_base"][key]
                pair["net"] = pair["gained"] - pair["lost"]
                require(pair["net"] == row["total"][key] - rows["base"]["total"][key], key)
            changes[suite][name] = {q: [baseline[q]["first"], judged[q]["first"]] for q in ids
                                    if baseline[q]["first"] != judged[q]["first"]}
        report[suite] = rows
    return report, changes


def jdev(profile):
    s = load(OUT / f"calibration-{profile}.json")["scores"]["J"]
    rows = dev_rows()["J"]
    require({r["key"] for r in rows} == s.keys() and all(len(r["docs"]) == len(s[r["key"]])
            for r in rows), "J-dev inventory")
    # Rows with no candidates have no model score. Report both the scored subset and the entire pipeline.
    def tops(label):
        return [max(s[r["key"]], default=-math.inf) for r in rows if bool(r["targets"]) == label]

    pos, neg = tops(True), tops(False)
    return dict(scored=m.auroc(list(filter(math.isfinite, pos)), list(filter(math.isfinite, neg))),
                all_rows=m.auroc(pos, neg), no_candidates=[pos.count(-math.inf), neg.count(-math.inf)])


def history(profiles, frozen):
    rows, _ = ev.historical()
    archive = OLD / "evaluation"
    prev = load(archive / "old-instinct-2b-int8/history.json")
    p0 = load(archive / "instinct-2b-int8/history.json")
    require(ev.fingerprint(rows) == prev["signature"]["inputs_sha256"] == p0["signature"]["inputs_sha256"],
            "history inputs")
    runs = {"e2-0.20": prev["results"]["0.2"], "e2-0.10": ev.regression(rows, prev["logits"], .10),
            "P0-0.55": p0["results"]["0.55"]}
    old = load(ROOT / "results/sidecar-20261220/threshold.json")["cuts"]
    for k, v in (("e2-0.20", "0.2"), ("e2-0.10", "0.1")):
        require(runs[k]["metrics"] == old[v], "old threshold comparison")
    for name in profiles:
        raw = load(OUT / f"{name}-history.json")
        require(raw["cut"] == frozen["profiles"][name]["cuts"]["primary"] and raw["frozen"] == LOCK,
                "primary cut")
        runs[name] = ev.regression(rows, raw["logits"], raw["cut"])
        require(runs[name] == raw["results"], "historical replay mismatch")

    def hits(run, group):
        out = set()
        for r in rows:
            if r["group"] != group:
                continue
            q = r["key"]
            shown = runs[run]["full"][q]
            if group == "test" and set(shown[:5]) & set(r["targets"]):
                out.add(common.qid(group, q))
            elif group == "tasks":
                out.update(common.qid(group, q + "/" + t) for t in set(shown) & set(r["targets"]))
        return out

    diff = {}
    for name in profiles:
        diff[name] = {}
        for ref in ("e2-0.20", "e2-0.10", "P0-0.55"):
            diff[name][ref] = {}
            for group in ("test", "tasks"):
                a, b = hits(name, group), hits(ref, group)
                diff[name][ref][group] = dict(gained=sorted(a-b), lost=sorted(b-a))
    return {k: v["metrics"] for k, v in runs.items()}, diff


def gates(stages, hist, name):
    checks = {}
    for stage, data in stages.items():
        p = data["locomo"][name]["vs_base"]
        checks[stage] = dict(hit1=p["hit1"]["net"] >= -15, hit5=p["hit5"]["net"] >= -8,
                             mrr=p["mrr"][1] >= -.005)
    g = stages["wide"]["locomo"][name]["gap"]
    auc = stages["fixed"]["lme"][name]["top"]["auroc"]
    h = hist[name]["test"]
    push = dict(hit=h["hit5"] >= 143, wrong=h["wrong_full_answerable"] <= 21, extra=h["nontarget_full"] <= 32,
                empty=h["noise_rows"] <= 14, tasks=hist[name]["tasks"]["targets_in_full"] >= 12)
    return dict(binding=name == "bf16", ranking=checks, push=push,
                passed=[all(all(v.values()) for v in checks.values()), g["attained"] and g["fraction"] <= .59,
                        auc >= .93, all(push.values())])


def build(profiles=PROFILES):
    frozen = validate()
    stages, changes = {}, {}
    gold = m.golds()
    for stage in ("fixed", "wide"):
        stages[stage], changes[stage] = ranking(stage, gold, profiles)
    prior = load(common.OUT / "summary.json")
    for stage, data in stages.items():
        for suite in common.SUITES:
            before = prior[stage][suite]["metrics"]["i2b-base"]["all"]
            now = data[suite]["base"]["total"]
            require(all(abs(now[k] - v) <= (1e-14 if k == "mrr" else 0) for k, v in before.items()),
                    f"base ranking {stage} {suite}")
    ref = stages["wide"]["locomo"]["base"]["gap"]
    require((ref["gap"], ref["test"]["extra"], ref["test_five"]["extra"]) == (3., 1720, 3041), "gap control")
    require(round(stages["fixed"]["lme"]["base"]["top"]["auroc"], 4) == .9475, "base abstention")
    hist, changes["history"] = history(profiles, frozen)
    report = dict(frozen=LOCK, winner=frozen["winner"], profiles=frozen["profiles"], stages=stages,
                  history=hist, jdev={k: jdev(k) for k in profiles},
                  gates={k: gates(stages, hist, k) for k in profiles},
                  sources={p.name: sha(p) for k in profiles for stage in ("fixed", "wide", "history")
                           for p in [OUT / f"{k}-{stage}.json"]})
    return report, changes


def deliver(verify):
    report, changes = build()
    transfer = OUT / "transfer.json"
    check = load(OUT / "check-3080.json")
    require(sha(transfer) == check["transfer"] and check["frozen"] == LOCK, "remote provenance")
    pairs = check["pairs"]
    require(len(pairs) == check["n"] == 100 and max(abs(x-y) for x,y in pairs) == check["abs_max"]
            and sum(x == y for x,y in pairs) == check["identical"]
            and sum((x >= 0) != (y >= 0) for x,y in pairs) == check["sign_flips"], "cross-host check")
    for name in PROFILES:
        report["profiles"][name]["runtime"] = {
            s: load(OUT / f"{name}-{s}.json")["device"] for s in ("fixed", "wide", "history")}
    report["remote"] = {k:v for k,v in check.items() if k != "pairs"}
    outputs = {OUT / "summary.json": report, OUT / "changes.json": changes}
    selection = load(PICK)
    for arm, spec in load(PLAN)["candidates"].items():
        folder = RUNS / spec["run"]
        win = selection["winner"]["arm"] == arm
        rec = dict(arm=arm, selected_epoch=selection["winner"]["epoch"] if win else None,
                   epochs=[r for r in selection["candidates"] if r["arm"] == arm],
                   manifest_sha256=sha(folder / "manifest.json"), selection_sha256=sha(PICK),
                   frozen_sha256=LOCK, regression=win)
        outputs[folder / "selection-20261220.json"] = rec
        if win:
            outputs[folder / "results/regression-20261220.json"] = report
        else:
            outputs[folder / "results/internal-20261220.json"] = dict(epochs=rec["epochs"], reference=selection["P0"],
                reason="Not selected on internal development data. No public or historical regression.")
    for path, obj in outputs.items():
        if verify:
            require(load(path) == obj, f"mismatch in {path}")
        else:
            record(path, obj)
    print("verified" if verify else "recorded", report["gates"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="create new reports, never overwrite")
    deliver(not parser.parse_args().write)
