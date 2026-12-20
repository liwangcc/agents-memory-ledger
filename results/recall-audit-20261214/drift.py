"""Paired strict-logit shifts. Take a maximum within each query, then compare the same questions."""
import json

import numpy as np

from dev import out, load, run, scenario, b1, replay


def describe(series):
    series = np.array(series)
    d = series[:,2] - series[:,1]
    return dict(n=len(d), medians=np.median(series, axis=0).tolist(), up=int(sum(d>0)),
                flat=int(sum(d==0)), down=int(sum(d<0)), median_delta=float(np.median(d)),
                p25=float(np.quantile(d,.25)), p75=float(np.quantile(d,.75)),
                crossed_up=int(sum((series[:,1]<0)&(series[:,2]>=0))),
                crossed_down=int(sum((series[:,1]>=0)&(series[:,2]<0))))


def sweep(rows, scores):
    # Every possible KEEP=ADD threshold, including 0.2, with no splitting of ties.
    from agents_memory_ledger.engine.semantic import judged_recall as rule
    threshold = set([0., .2, 1.])
    eligible = []
    for row in rows:
        k = row["key"]
        t = set(row["targets"])
        allowed = t | set(row.get("ok", []))
        ps = []
        for d in row["docs"]:
            if d["key"] in row["base"] or (row["ask"] and d["addable"]):
                p = rule.probability(scores[k][d["key"]], d["words"], d["rank"] == 0)
                ps.append((p, d["key"]))
        ps.sort(key=lambda d:-d[0])
        ps = ps[:7]
        eligible.append((t, allowed, ps))
        threshold.update(p for p,_ in ps)
    def one(cut):
        h = w = z = m = e = 0
        for t, allowed, ps in eligible:
            seq = [fid for p,fid in ps if p >= cut]
            bad = len(set(seq) - allowed)
            hit = set(seq[:5]) & t
            h += bool(hit)
            w += bad
            z += not t and bad > 0
            m += len(t) > 1 and t == hit
            e += t == hit and bad == 0
        return dict(H=h, W=w, Z=z, E=e, M=m, cut=cut)
    baseline = replay(rows, scores)
    assert all(baseline[k] == v for k,v in one(.2).items() if k!="cut")
    options = [one(x) for x in sorted(threshold)]
    return {rule_name:max([r for r in options if r["W"] <= 25 and r["Z"] <= zlim],
                          key=lambda r: (r["H"],r["E"],r["M"],-r["W"],-r["Z"]))
            for rule_name,zlim in (("W25",123),("W25_Z10",10))}


if __name__ == "__main__":
    report = {}
    j = load(b1 / "jdev.json")
    s = load(scenario / "features.json")["features"]
    arms = [load(run / f"selection/epoch-{epoch}.json") for epoch in (1,2,3)]
    for tag, cases in (("jdev",j),("sdev",s)):
        pool = {"positive_best": [], "empty_best": [], "all_targets": [], "empty_all": []}
        for row in cases:
            k = row["key"]
            target = set(row["targets"])
            vals = [[arm[tag][k][d["key"]] for arm in arms] for d in row["docs"]
                    if d["key"] in target or (not target and d["key"] not in row.get("ok", []))]
            if vals:
                pool["positive_best" if target else "empty_best"].append(np.max(vals, axis=0))
                pool["all_targets" if target else "empty_all"].extend(vals)
        report[tag] = {k:describe(v) for k,v in pool.items()}
    live = {r["key"]:{d["key"]:d["A"] for d in r["docs"]} for r in j}
    report["exploratory_maxima"] = {arm:sweep(j,scores) for arm,scores in
                                     [("LIVE",live)]+[(f"B2-{i+1}",a["jdev"]) for i,a in enumerate(arms)]}
    print(json.dumps(report, indent=1))
    (out / "drift.json").write_text(json.dumps(report, indent=1)+"\n", encoding="utf8")
