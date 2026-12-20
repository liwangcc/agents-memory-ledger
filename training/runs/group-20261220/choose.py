"""Read-only verification of all six local checkpoints and the internal-dev-only decision."""
from collections import defaultdict
import hashlib
import json
import math
import sys

from plan import ROOT, OUT, PLAN, HERE, group_key

RUNS = ROOT / "training/runs"
PICK = OUT / "selected.json"
FROZEN = OUT / "frozen.json"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def record(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write((json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=1) + "\n").encode())


def measure(scores):
    groups = defaultdict(list)
    assert len(scores) == len({s["id"] for s in scores}) == 3339
    losses = []
    for s in scores:
        groups[group_key(s["id"])].append(s)
        z = (1-2*s["y"])*s["value"]
        losses.append(max(z,0) + math.log1p(math.exp(-abs(z))))
    rr = []
    for rows in groups.values():
        if len({s["y"] for s in rows}) == 2:
            ordered = sorted(rows, key=lambda s: (-s["value"],s["id"]))
            rr.append(1/next(i for i,s in enumerate(ordered,1) if s["y"]))
    assert len(rr) == 147
    loss, mrr = math.fsum(losses)/3339, math.fsum(rr)/147
    return dict(mrr=mrr, hit1=rr.count(1.), loss=loss, value=mrr-.10*loss)


def choose():
    assert sha(PLAN) == "bcdab66d79e656cf9d9347e4af1f26afdee3321c52824f9408c0962e4a7c0a70"
    spec = load(PLAN)
    for p, digest in spec["hashes"].items():
        assert sha(ROOT / p) == digest, p
    results = []
    reference = RUNS / "judge-instinct-2b-20261218-1"
    expected = load(reference / "manifest.json")["checkpoints"][2]["files"]["internal.json"]
    prior = reference / "epoch-3/internal.json"
    assert sha(prior) == expected
    control = load(prior)["scores"]
    for arm, recipe in spec["candidates"].items():
        dest = RUNS / recipe["run"]
        meta = load(dest / "manifest.json")
        assert meta["status"] == "awaiting_selection" and meta["optimizer_steps"] == 5709
        assert meta["trainer_sha256"] == sha(HERE / "fit_group.py") and meta["plan_sha256"] == sha(PLAN)
        assert meta["batch_plan"] == spec["schedule"] and meta["data"]["encoded_rows_sha256"] == spec["encoded"]
        assert meta["hyperparameters"] == {**spec["shared"], **recipe}
        assert sha(dest / "dev.json") == meta["dev_sha256"]
        assert load(dest / "dev.json")["epochs"] == meta["checkpoints"] and len(meta["checkpoints"]) == 3
        for epoch, rec in enumerate(meta["checkpoints"], 1):
            assert rec["epoch"] == epoch and rec["steps"] == 1903 and rec["pairs"] == 30434
            for k in ("consistency", "fresh_reload"):
                assert rec[k]["passed"] and rec[k]["n"] == 100 and rec[k]["max_absolute_difference"] <= .001
            path = dest / f"epoch-{epoch}"
            for k,v in rec["files"].items():
                assert sha(path / k) == v
            scores = load(path / "internal.json")["scores"]
            assert [(s["id"],s["y"]) for s in scores] == [(s["id"],s["y"]) for s in control]
            results.append(dict(arm=arm, epoch=epoch, **measure(scores), sha256=rec["files"]["instinct.safetensors"],
                                path=(path / "instinct.safetensors").relative_to(ROOT).as_posix()))
    best = min(results, key=lambda r: (-r["value"], -r["hit1"], r["loss"], r["epoch"], r["arm"]))
    return dict(plan=sha(PLAN), P0=measure(control), candidates=results, winner=best)


def selected():
    pick = load(PICK)
    assert pick["plan"] == sha(PLAN)
    winner = pick["winner"]
    assert sha(ROOT / winner["path"]) == winner["sha256"]
    return winner


def freeze():
    assert choose() == load(PICK)
    profiles = {}
    for precision in ("bf16", "int8"):
        path = OUT / f"calibration-{precision}.json"
        obj = load(path)
        assert obj["selection"] == sha(PICK)
        profiles[precision] = dict(cuts=obj["cuts"], calibration_sha256=sha(path))
    record(FROZEN,dict(selection=sha(PICK), plan=sha(PLAN), winner=selected(), profiles=profiles,
                       scripts={p.name:sha(p) for p in (HERE / "choose.py", HERE / "score_group.py")}))
    print("FROZEN", sha(FROZEN), profiles)


if __name__ == "__main__":
    if sys.argv[1] == "pick":
        obj = choose()
        record(PICK,obj)
        print("P0",obj["P0"])
        for c in obj["candidates"]:
            print(c["arm"],c["epoch"],c["value"],c["hit1"],c["loss"])
        print(obj["winner"])
    elif sys.argv[1] == "freeze":
        freeze()
    else:
        assert choose() == load(PICK)
        print("VERIFIED", sha(PICK))
