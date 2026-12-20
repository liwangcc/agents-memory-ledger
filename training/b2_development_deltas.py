"""Explain rank and display changes from saved development receipts only. No refitting."""
from collections import Counter, defaultdict
from itertools import product

from b2_diagnostics import RUN, flow, local, load, require, file_sha, save, replay


def relationships(rows, scores):
    totals, ranks = Counter(), {}
    for r in rows:
        k, t = r["key"], set(r["targets"])
        s = scores[k]
        require(s.keys() == {x["key"] for x in r["docs"]} and t <= s.keys(), "incomplete J-dev candidates")
        neg = s.keys() - t - set(r["ok"])
        for yes, no in product(sorted(t), sorted(neg)):
            totals["higher" if s[yes] > s[no] else "lower" if s[yes] < s[no] else "tie"] += 1
        for fid in sorted(t):
            ahead = sum(s[x] > s[fid] for x in neg)
            tied = sum(s[x] == s[fid] for x in neg)
            ranks[k, fid] = dict(negatives_higher=ahead, negatives_tied=tied, negatives=len(neg))
    return dict(totals), ranks


def scene_changes(rows, before, after):
    result = defaultdict(Counter)
    for r in rows:
        k, targets = r["key"], set(r["targets"])
        a, b = set(before[k]["full"]), set(after[k]["full"])
        require(len(r["docs"]) <= 5 and a | b <= {x["key"] for x in r["docs"]}, "wrong S candidate set")
        result[k.split("/")[0]].update(exact=int(b == targets)-int(a == targets),
                                       noise=len(b-targets)-len(a-targets), targets=len(b & targets)-len(a & targets))
    return {k: dict(v) for k, v in result.items()}


def mismatches(pairs, scores, field):
    return [dict(position=i, key=r["id"], internal=r[field], selection=scores[r["id"]])
            for i, r in enumerate(pairs, 1) if r[field] != scores[r["id"]]]


def analyze():
    sel = RUN / "selection"
    report = load(sel / "diagnosis.json")
    require(report == replay(RUN), "inconsistent diagnostic replay")
    j = load(flow.s.DEV)
    s = load(flow.FEATURES)["features"]
    before = load(local.BUDGET)["receipts"]
    b1_path = RUN.parent / "judge-q3r-0.6b-20261214-b1-3080-1/selection/diagnosis.json"
    require(file_sha(b1_path) == load(flow.PREVIOUS)["files"][flow.rel(b1_path)], "B1 changed")
    b1 = load(b1_path)
    live, _ = relationships(j, {r["key"]: {d["key"]: d["A"] for d in r["docs"]} for r in j})
    epochs = []
    for entry in report["epochs"]:
        epoch = entry["epoch"]
        prev = b1["epochs"][epoch - 1]
        require(prev["epoch"] == epoch, "B1 order")
        b1_lost = {(r["key"], r["target"]) for r in prev["vs_live"]["losses"]}
        d = load(sel / f"epoch-{epoch}.json")
        counts, ranks = relationships(j, d["jdev"])
        missed = {(x["key"], x["target"]): x for x in entry["jdev"]["missed"]}
        lost = []
        for x in entry["j_vs_live"]["losses"]:
            key = x["key"], x["target"]
            lost.append(dict(**missed[key], **ranks[key], also_lost_in_b1=key in b1_lost))
        raw = load(RUN / f"epoch-{epoch}/internal.json")
        inventory = [r for r in raw["scores"] if not r["id"].startswith("scenario-v1/")]
        require(len(inventory) == 2932 and {x["id"] for x in inventory} == d["internal"].keys(), "bad dev data")
        epochs.append(dict(epoch=epoch, jdev_comparisons=counts, lost_vs_live=lost,
                           scene_delta=scene_changes(s, before, d["s_receipts"]),
                           reference100_diffs=mismatches(raw["reference"], d["internal"], "score"),
                           internal2932_diffs=mismatches(inventory, d["internal"], "value")))
    return dict(live_jdev_comparisons=live, epochs=epochs, diagnosis_sha256=file_sha(sel / "diagnosis.json"),
                b1_sha256=file_sha(b1_path))


if __name__ == "__main__":
    with local.local_recipe():
        result = analyze()
    path = RUN / "selection/development-deltas.json"
    save(path, result)
    print(file_sha(path))
