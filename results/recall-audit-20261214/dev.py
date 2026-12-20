"""Exploratory only. Replay the frozen development inputs. No model selection or acceptance data."""
import json
import csv
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from agents_memory_ledger.engine.semantic import judged_recall as rule

out = Path(__file__).parent
run = Path("training/runs/judge-q3r-0.6b-20261214-b2-4060-1")
scenario = Path("training/recall/scenario-v1/b2")
b1 = Path("benchmarks/results/scenario-v1/b1")


def load(path, digest=None):
    data = path.read_bytes()
    assert digest is None or hashlib.sha256(data).hexdigest() == digest
    return json.loads(data)


def replay(rows, scores, ref=None, promote=False, trace=None):
    result = Counter()
    for row in rows:
        key = row["key"]
        docs = row["docs"]
        facts = [dict(fact_id=d["key"], rank=d["rank"], cos=d["cos"], strict=scores[key][d["key"]])
                 for d in docs]
        yes = {d["key"] for d in docs if d["addable"]}
        words = {d["key"] for d in docs if d["words"]}
        full, ptr = rule.decide(facts, row["base"], words, row["ask"], .55, 7, yes.__contains__)
        if ref is not None:
            assert ref[key] == dict(full=full, pointers=ptr)
        if promote and not full and ptr:
            result["trigger"] += 1
            if promote == "unrestricted" or ptr[0] in yes:
                full, ptr = ptr[:1], ptr[1:]
                result["added"] += 1
        t = set(row["targets"])
        top = set(full[:5])
        bad = set(full) - t - set(row.get("ok", []))
        badptr = set(ptr) - t - set(row.get("ok", []))
        if trace is not None:
            trace[key] = dict(full=full, pointers=ptr)
        result.update(H=int(bool(t & top)), W=len(bad), E=int(t <= top and not bad),
                      Zany=int(not t and bool(bad or badptr)), wrong_pointer=len(badptr),
                      M=int(len(t) > 1 and t <= top), Z=int(not t and bool(bad)), U=len(t.intersection(full)))
    return dict(result)


def affine(x, y):
    def objective(p):
        z = x * p[0] + p[1]
        r = expit(z) - y
        return np.logaddexp(0., z * (1 - 2*y)).mean(), np.array([(x*r).mean(), r.mean()])
    fit = minimize(objective, [1., 0.], jac=True, method="L-BFGS-B",
                   bounds=[(0., None), (None, None)], options={"gtol": 1e-10, "ftol": 1e-13})
    assert fit.success
    return fit.x


if __name__ == "__main__":
    verdict = load(run / "selection/selection.json")
    assert verdict["status"] == "NO_CANDIDATE" and verdict["selected_epoch"] is None
    lock = load(scenario / "selection-lock-4060.json", verdict["lock_sha256"])
    for path in (b1 / "jdev.json", scenario / "features.json", scenario / "live-4060.json", Path(rule.__file__).resolve().relative_to(Path.cwd())):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == lock["local_files"][path.as_posix()]
    labels = {r["id"]: r["y"] for r in load(run / "epoch-1/internal.json")["scores"] if r["id"].startswith("lib_")}
    groups = np.array([key.split("/")[0] for key in labels])
    y = np.array(list(labels.values()))
    assert len(labels) == 2592 and y.sum() == 87
    j = load(b1 / "jdev.json")
    s = load(scenario / "features.json")["features"]
    assert len(j) == 258 and len(s) == 88 and all(r["group"] == "dev" for r in j)
    live_s = load(scenario / "live-4060.json")
    live = dict(jdev={r["key"]: {d["key"]: d["A"] for d in r["docs"]} for r in j},
                receipts={r["key"]: r["A"] for r in j}, sdev=live_s["scores"],
                s_receipts=live_s["receipts"], internal=load(b1 / "live-dev.json")["scores"])
    arms = {"LIVE": live}
    for entry in verdict["results"]:
        epoch = entry["epoch"]
        arms[f"B2-{epoch}"] = load(run / f"selection/epoch-{epoch}.json", entry["detail_sha256"])

    def loss(x):
        return float(np.logaddexp(0., x * (1 - 2*y)).mean())

    losses = load(run / "selection/development-deltas.json")["epochs"][1]["lost_vs_live"]
    assert len(losses) == 15

    def stats(arm, a=1., b=0., blend=0., promote=False, verify=False):
        def convert(x, base):
            return (1-blend) * (a*x + b) + blend*base
        values = np.array([convert(arm["internal"][k], live["internal"][k]) for k in labels])
        result = {"old_loss": loss(values)}
        for name, rows, key, ref in (("J", j, "jdev", "receipts"), ("S", s, "sdev", "s_receipts")):
            scores = {q: {d: convert(v, live[key][q][d]) for d, v in docs.items()}
                      for q, docs in arm[key].items()}
            trace = {}
            result[name] = replay(rows, scores, arm[ref] if verify else None, promote, trace)
            if name == "J" and arm is arms["B2-2"]:
                def where(q, fid):
                    rec = trace[q]
                    if fid in rec["full"][:5]:
                        return "full"
                    return "tail" if fid in rec["full"] else "pointer" if fid in rec["pointers"] else "absent"
                result["lost15"] = [dict(key=v["key"], target=v["target"], b1=v["also_lost_in_b1"],
                                         location=where(v["key"], v["target"])) for v in losses]
                for tag, other in (("live", live), ("e2", arm)):
                    gone = []
                    gains = []
                    for row in rows:
                        q = row["key"]
                        old = set(other[ref][q]["full"][:5]) & set(row["targets"])
                        new = set(trace[q]["full"][:5]) & set(row["targets"])
                        gone.extend([q, fid] for fid in sorted(old-new))
                        gains.extend([q, fid] for fid in sorted(new-old))
                    result["lost_vs_" + tag] = gone
                    result["gained_vs_" + tag] = gains
        return result

    results = {}
    for name, arm in arms.items():
        raw = stats(arm, verify=True)
        if name != "LIVE":
            saved = verdict["results"][int(name[-1])-1]
            assert abs(raw["old_loss"] - saved["old_loss"]) < 1e-12
        else:
            saved = {"jdev": lock["live_j"], "sdev": lock["live_s"]}
        for tag, split in (("J", "jdev"), ("S", "sdev")):
            assert all(raw[tag][k] == val for k, val in saved[split].items() if k in raw[tag])
        x = np.array([arm["internal"][k] for k in labels])
        a, b = affine(x, y)
        pred = x.copy()
        folds = {}
        for group in sorted(set(groups)):
            keep = groups != group
            aa, bb = affine(x[keep], y[keep])
            pred[~keep] = x[~keep] * aa + bb
            folds[str(group)] = [aa, bb]
        results[name] = dict(original=raw, empty_first=stats(arm, promote=True),
                             unrestricted_first=stats(arm, promote="unrestricted"),
                             affine_old_dev=dict(a=a, b=b, folds=folds, oof_loss=loss(pred), **stats(arm, a, b)),
                             equal_weight_live=stats(arm, blend=.5))
    (out / "dev.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    with (out / "b2-lost15.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        variants = results["B2-2"]
        writer.writerow(["key", "target", "also_lost_in_b1", "cosine_rank", "strict", "negatives_higher", *variants])
        for i, v in enumerate(losses):
            locations = [item["lost15"][i]["location"] for item in variants.values()]
            assert locations[0] == v["location"]
            writer.writerow([v["key"], v["target"], v["also_lost_in_b1"], v["rank"], v["strict"],
                             v["negatives_higher"], *locations])
    for arm, cases in results.items():
        for case, metrics in cases.items():
            print(arm, case, round(metrics["old_loss"], 6), round(metrics.get("oof_loss", 0), 6),
                  metrics["J"], metrics["S"])
