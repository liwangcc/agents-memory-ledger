"""Regression only. Requires a completed, independently verifiable development freeze."""
import argparse
from collections import Counter
import math
from pathlib import Path
import sys
import time

from score_20261218 import (ROOT, OUT, LOCK, PROFILES, load, save, require, file_sha,
                            scorer, device_stats, verify_freeze, fingerprint, policy)
sys.path.insert(0, str(ROOT / "benchmarks"))


def historical():
    import judge
    rows, control = judge.cases(ROOT.parent / "hermes-optimization/memory/recall-race")
    rows = [r for r in rows if r["group"] != "dev"]
    require(len(rows) == 396, "failed historical inventory")
    return rows, control


def replays(rows, scores, value):
    full, pointers = {}, {}
    with policy.threshold(value):
        for r in rows:
            k = r["key"]
            full[k], pointers[k] = policy.decide(r, scores[k])
    return full, pointers


def regression(rows, scores, value):
    import judge
    full, pointers = replays(rows, scores, value)
    groups = {g: [r for r in rows if r["group"] == g] for g in ("test", "tasks")}
    groups["tasks_without_t12"] = [r for r in groups["tasks"] if r["key"] != "task:T12"]
    result = {g: judge.metrics(batch, full) for g, batch in groups.items()}
    for g, batch in groups.items():
        totals = Counter()
        for r in batch:
            totals.update(policy.count(r, full[r["key"]], pointers[r["key"]]))
        result[g].update(multi=totals["multi"], multi_all=totals["multi_all"], all5=totals["all"],
                         found5=totals["found"], wrong_pointers=totals["wrong_pointers"])
    return dict(metrics=result, full=full, pointers=pointers)


def evidence(rows, shown, suite):
    """A top-5 comparison. Keep unlabelled LoCoMo separate. Count distinct turns in LME."""
    totals = Counter()
    for r in rows:
        ids = shown[r["key"]][:5]
        if suite == "lme":
            ids = [x.split("P", 1)[0] for x in ids]
        refs = set(r["targets"])
        if suite == "locomo" and not refs:
            totals.update(unlabelled=1, unlabelled_with_text=int(bool(ids)), unlabelled_bodies=len(ids))
            continue
        hits = len(set(ids) & refs)
        extra = len(ids) - hits
        totals.update(n=1, answerable=int(bool(refs)), hit=int(hits > 0), all=int(bool(refs) and hits == len(refs)),
                      multi=int(len(refs) > 1), multi_all=int(len(refs) > 1 and hits == len(refs)),
                      targets=len(refs), found=hits, bodies=len(ids), extra=extra, empty=int(not refs),
                      extra_answerable=extra if refs else 0, noise_rows=int(not refs and bool(ids)),
                      exact=int(not extra and hits == len(refs)))
        if suite == "lme":
            totals.update(latest_hit=int(bool(refs) and r["latest"] in ids))
    return dict(totals)


def compare_public(rows, scores, cut, suite):
    full, _ = replays(rows, scores, cut)
    result = dict(metrics=evidence(rows, full, suite), shown=full)
    if suite == "locomo":
        dense = [dict(r, docs=[dict(d, words=False) for d in r["docs"][:5]]) for r in rows]
        dense_scores = {k: v[:5] for k, v in scores.items()}
        dense_full, _ = replays(dense, dense_scores, cut)
        result.update(dense_only=evidence(dense, dense_full, suite))
        result["categories"] = {str(c): evidence([r for r in rows if r["category"] == c], full, suite)
                                for c in sorted({r["category"] for r in rows})}
    return result


def peers(groups):
    ref = {}
    for suite, rows in groups.items():
        if not rows[0].get("peers"):
            continue
        ref[suite] = {}
        for mode in rows[0]["peers"]:
            shown = {r["key"]: r["peers"][mode] for r in rows}
            ref[suite][mode] = evidence(rows, shown, suite)
    return ref


def score_rows(rows, read):
    # Single calls for the official ten-candidate regression. Bound the 24/30/60-way diagnostics.
    logits = {}
    for i, r in enumerate(rows, 1):
        docs = [d["doc"] for d in r["docs"]]
        logits[r["key"]] = [v for pos in range(0, len(docs), 10)
                            for v in read(r["q"], docs[pos:pos+10])]
        if i % 200 == 0:
            print(i, "/", len(rows), flush=True)
    require(len(logits) == len(rows), "duplicate key")
    return logits


def fixtures(path):
    meta = load(OUT / "fixtures.json")
    groups = load(path)
    require(meta["frozen_sha256"] == file_sha(LOCK)
            and {k: fingerprint(v) for k, v in groups.items()} == meta["fixtures"], "fixture drift")
    return groups


def run(name, path):
    import judge
    spec = verify_freeze()
    arm = spec["models"][name]
    profile = name.removeprefix("old-")
    folder = OUT / "evaluation" / name
    start = time.monotonic()
    groups = fixtures(path)
    history, control = historical()
    common = dict(frozen_sha256=file_sha(LOCK), profile=profile, adapter_sha256=arm["model"]["sha256"],
                  runner_sha256=file_sha(Path(__file__)), scorer_sha256=file_sha(Path(policy.__file__)))
    read = scorer(profile, arm["model"])
    cuts = sorted(set(arm["cuts"].values()))
    for suite, rows in dict(history=history, **groups).items():
        dest = folder / f"{suite}.json"
        signature = dict(**common, inputs_sha256=fingerprint(rows), cuts=arm["cuts"])
        if dest.exists():
            require(load(dest)["signature"] == signature, "unexpected previous evaluation")
            continue
        t = time.monotonic()
        print("BEGIN", name, suite, len(rows), flush=True)
        logits = score_rows(rows, read)
        if suite == "history":
            results = {str(c): regression(rows, logits, c) for c in cuts}
            latency = judge.measurement(read, rows)
        else:
            results = {str(c): compare_public(rows, logits, c, suite) for c in cuts}
            latency = None
        save(dest, dict(signature=signature, logits=logits, results=results, latency=latency, runtime=device_stats(t)))
        print("DONE", name, suite, round(time.monotonic()-t, 1), flush=True)
    print("EVALUATED", name, device_stats(start), flush=True)


def summarize(path):
    spec = verify_freeze()
    groups = fixtures(path)
    history, control = historical()
    result = dict(frozen_sha256=file_sha(LOCK), archived_decision_model=control, peers=peers(groups),
                  models={}, results_sha256={})
    for name, arm in spec["models"].items():
        metrics = {}
        for suite, rows in dict(history=history, **groups).items():
            source = OUT / "evaluation" / name / f"{suite}.json"
            raw = load(source)
            sig = raw["signature"]
            require(file_sha(LOCK) == sig["frozen_sha256"] and sig["inputs_sha256"] == fingerprint(rows)
                    and sig["cuts"] == arm["cuts"] and sig["adapter_sha256"] == arm["model"]["sha256"],
                    "receipt mismatch")
            result["results_sha256"][source.relative_to(OUT).as_posix()] = file_sha(source)
            if suite == "history":
                metrics.update(latency=raw["latency"], runtime=raw["runtime"])
            for k, cut in arm["cuts"].items():
                answer = raw["results"][str(cut)]
                replay = (regression(rows, raw["logits"], cut) if suite == "history"
                          else compare_public(rows, raw["logits"], cut, suite))
                require(answer == replay, f"replay mismatch {name} {k} {suite}")
                metrics.setdefault(k, dict(threshold=cut))[suite] = answer["metrics"]
                if suite == "locomo":
                    metrics[k]["locomo_dense"] = answer["dense_only"]
        result["models"][name] = metrics
    dest = OUT / "comparison.json"
    if dest.exists():
        require(load(dest) == result, "summary drift")
    else:
        save(dest, result)
    print("COMPARISON VERIFIED", file_sha(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=["summary", *PROFILES, *("old-" + x for x in PROFILES)])
    p.add_argument("path", type=Path)
    args = p.parse_args()
    if args.name == "summary":
        summarize(args.path)
    else:
        run(args.name, args.path)
