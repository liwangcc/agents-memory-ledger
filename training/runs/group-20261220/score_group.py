"""One offline model per process. Only development inputs before freeze. No serving registration."""
import os
from pathlib import Path
import sys
import time

from choose import HERE, OUT, ROOT, FROZEN, PICK, load, record, selected, sha
import recall_policy_20261218 as policy
from score_20261218 import device_stats, score, scorer
from scenario_keywords import require


def score_public(precision, read, frozen):
    sys.path.insert(0, str(HERE.parent / "rerank-cross-20261219"))
    from common import MICROBATCH, WARMUP, rows, PLAN, OUT as cross
    from evaluate_20261218 import historical, regression, fingerprint
    import torch
    for stage in ("fixed", "wide"):
        start = time.monotonic()
        groups = rows(stage)
        scores, times = {}, {}
        pools = load(cross / "pools" / (stage + ".json"))
        if stage == "wide":
            pools = pools["pools"]
        for suite, batch in groups.items():
            scores[suite], times[suite] = {}, {}
            for n, r in enumerate(batch[:WARMUP] + batch):
                docs = [v for _,v in r["docs"]]
                k = r["qid"]
                require([key for key,_ in r["docs"]] == pools[suite][k], "candidate drift")
                torch.cuda.synchronize()
                tick = time.perf_counter()
                values = [v for i in range(0,len(docs),MICROBATCH) for v in read(r["q"],docs[i:i+MICROBATCH])]
                torch.cuda.synchronize()
                if n < WARMUP:
                    continue
                times[suite][k] = time.perf_counter()-tick
                scores[suite][k] = values
                if (n-WARMUP+1)%200 == 0:
                    print(stage, suite, n-WARMUP+1, len(batch), flush=True)
        record(OUT / f"{precision}-{stage}.json", dict(frozen=sha(FROZEN), protocol=sha(PLAN),
               scores=scores, seconds=times, device=device_stats(start)))
        print(stage, device_stats(start), flush=True)
    start = time.monotonic()
    rows, _ = historical()
    archived = load(policy.OUT / "evaluation/old-instinct-2b-int8/history.json")
    require(fingerprint(rows) == archived["signature"]["inputs_sha256"], "history drift")
    logits = score(rows, read)
    cut = frozen["profiles"][precision]["cuts"]["primary"]
    result = regression(rows, logits, cut)
    record(OUT / f"{precision}-history.json", dict(frozen=sha(FROZEN), cut=cut, logits=logits,
           results=result, device=device_stats(start)))
    print("history", result["metrics"])


def main(phase, precision):
    print("SCORE", phase, precision, "pid", os.getpid(), flush=True)
    start = time.monotonic()
    winner = selected()
    profile = "instinct-2b-" + precision
    if phase == "dev":
        require(not FROZEN.exists(), "already frozen")
        dev = policy.dev_rows()
    else:
        frozen = load(FROZEN)
        require(frozen["selection"] == sha(PICK) and winner == frozen["winner"] and
                frozen["scripts"]["score_group.py"] == sha(Path(__file__)), "frozen scorer drift")
        require(not (OUT / f"{precision}-fixed.json").exists(), "no repeated regressions")
    # Same offline loader as 2026-12-18. The temporary allowlist is scoped to the load, never the installed product.
    read = scorer(profile, dict(path=winner["path"], sha256=winner["sha256"], selection=True))
    if phase == "dev":
        logits = {g:score(rows,read) for g,rows in dev.items()}
        result = policy.calibrate(dev, logits)
        cuts = {k:result[k]["threshold"] if result[k] else None for k in ("primary","quiet","recall_floor","budget")}
        record(OUT / f"calibration-{precision}.json", dict(selection=sha(PICK), inputs=policy.DEV_HASH,
               cuts=cuts, calibration=result, scores=logits, device=device_stats(start)))
        print("CALIBRATED", profile, cuts, device_stats(start))
    else:
        score_public(precision,read,frozen)


if __name__ == "__main__":
    assert sys.argv[1] in ("dev","public") and sys.argv[2] in ("bf16","int8")
    main(*sys.argv[1:])
