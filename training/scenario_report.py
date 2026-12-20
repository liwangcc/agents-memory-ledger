"""Post-selection J-dev and internal dev reporting only. Never selects a checkpoint."""
from collections import Counter
from pathlib import Path
import math

from scenario_keywords import ROOT, SPEC, B1, WORK, load, require, save
from scenario_select import DEV, j_metrics
from v4_data import file_sha

RUN = ROOT / "training/runs/judge-q3r-0.6b-20261214-b1-3080-1"
LOCK = B1 / "selection-lock-3080.json"
PACKAGE = WORK / "ledger-3080-b1-20261214-1.zip"
A = ROOT / "benchmarks/results/task-v2/history-review-20261214/dev_scores.json"
SEL = RUN / "selection"


def diagnostic(rows, previous, current, scores):
    counts, losses = Counter(), []
    for r in rows:
        k = r["key"]
        t = set(r["targets"])
        before, after = previous[k], current[k]
        old, new = set(before["full"][:5]), set(after["full"][:5])
        counts.update(hit_loss=int(bool(old & t) and not new & t), hit_gain=int(bool(new & t) and not old & t),
                      lost_targets=len((t & old)-new), gained_targets=len((t & new)-old))
        for target in sorted((t & old)-new):
            d = next(d for d in r["docs"] if d["key"] == target)
            where = ("tail" if target in after["full"] else "pointer" if target in after["pointers"] else "absent")
            counts[where] += 1
            if d["rank"] < 2:
                counts["top2_" + where] += 1
            losses.append(dict(key=k, target=target, multiple=len(t)>1, location=where, rank=d["rank"]+1,
                               cos=d["cos"], words=d["words"], strict=scores[k][target],
                               other_targets_retained=sorted(t & new)))
    return dict(counts=dict(counts), losses=losses)


def old_scores(dev, outputs):
    old = [s for s in dev if s["id"].startswith("lib_")]
    require(len(old) == 2592 and sum(x["y"] for x in old) == 87, "old development set mismatch")
    total = sum(math.log1p(math.exp((1-2*s["y"])*outputs[s["id"]])) for s in old)
    return dict(loss=total / len(old), false_negative=sum(x["y"] and outputs[x["id"]] < 0 for x in old),
                false_positive=sum(not x["y"] and outputs[x["id"]] >= 0 for x in old))


def main():
    rows, ref, lock = load(DEV), load(A), load(LOCK)
    require(ref["adapter"] == "aebaf0337b5b5d478ee4b420126b20021b2c05c26cccfcb1f743845af9f2311e"
            and ref["versions"] == lock["scorer"]["versions"], "wrong reference")
    m = load(SEL / "selection.json")
    require(m["lock_sha256"] == file_sha(LOCK) and m["manifest_sha256"] == file_sha(RUN / "manifest.json"),
            "wrong selection")
    live = {r["key"]: r["A"] for r in rows}
    base, trace = j_metrics(rows, ref["jdev"])
    require((base["H"], base["W"], base["M"], base["E"]) == (114, 19, 10, 211), "A J-dev drift")
    internal = ref["internal"]
    live_dev = load(WORK / "live-dev.json")
    report = dict(status=m["status"], selected_epoch=m["selected_epoch"], lock_sha256=file_sha(LOCK),
                  package_sha256=file_sha(PACKAGE), a_sha256=file_sha(A), selection_sha256=file_sha(SEL / "selection.json"),
                  live=dict(jdev=lock["live"], old=old_scores(internal, live_dev["scores"]), contrast=lock["c68"]),
                  reference=dict(jdev=base, old=old_scores(internal, {x["id"]: x["value"] for x in internal})),
                  epochs=[])
    for item in m["results"]:
        p = SEL / ("epoch-%d.json" % item["epoch"])
        require(file_sha(p) == item["detail_sha256"], "changed epoch receipts")
        d = load(p)
        j, actual = j_metrics(rows, d["jdev"])
        require(j == item["jdev"] and actual == d["receipts"], "inconsistent replay")
        report["epochs"].append(dict(epoch=item["epoch"], old=old_scores(internal, d["internal"]), jdev=j,
                                     vs_live=diagnostic(rows, live, actual, d["jdev"]),
                                     vs_a=diagnostic(rows, trace, actual, d["jdev"])))
    save(SEL / "diagnosis.json", report)
    print(report["live"]["old"], report["reference"]["old"])
    for e in report["epochs"]:
        print(e["epoch"], e["old"], e["jdev"], e["vs_live"]["counts"], e["vs_a"]["counts"])


if __name__ == "__main__":
    main()
