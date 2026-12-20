"""Audit routes, first-stage ceilings, paired changes and fixed ranking budgets. No model changes."""
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

from score_20261218 import (OUT, ROOT, LOCK, RUNS, RUN, DEV, policy, PROFILES, verify_freeze,
                            file_sha, require, load, save, fingerprint)
from evaluate_20261218 import fixtures, evidence
from fixtures_20261218 import INPUTS
import profile_replay


def cache(path, data):
    if path.is_file():
        require(load(path) == data, f"existing audit differs: {path}")
    else:
        save(path, data)


def routed(r, scores, profile, digest):
    docs = r["docs"]
    facts = [dict(fact_id=d["key"], rank=d["rank"], cos=d["cos"], strict=v)
             for d, v in zip(docs, scores, strict=True)]
    words = {d["key"] for d in docs if d["words"]}
    allowed = {d["key"] for d in docs if d["addable"]}
    return policy.rule.decide(facts, r["base"], words, r["ask"], .55, 7, allowed.__contains__,
                              judge_profile=profile, judge_adapter_sha256=digest)


def stage(rows, shown, suite):
    c = Counter()
    for r in rows:
        refs = set(r["targets"])
        if not refs:
            continue
        def unit(k):
            return k.split("P", 1)[0] if suite == "lme" else k
        pool = {unit(d["key"]) for d in r["docs"]}
        hits = {unit(k) for k in shown[r["key"]][:5]} & refs
        c.update(answerable=1, pool_hit=int(bool(pool & refs)), pool_all=int(refs <= pool),
                 available=len(pool & refs), absent=len(refs - pool), missed_by_rerank=len((refs & pool) - hits),
                 no_hit_after_rerank=int(bool(pool & refs) and not hits), found=len(hits))
    return dict(c)


def fixed(rows, logits, suite):
    # Score-order diagnostic at fixed output lengths, without applying or tuning a cutoff.
    rank = {}
    for r in rows:
        docs = r["docs"]
        order = [(d["key"], policy.rule.probability(v, d["words"], d["rank"] == 0))
                 for d, v in zip(docs, logits[r["key"]], strict=True)]
        rank[r["key"]] = [i for i, _ in sorted(order, key=lambda x: -x[1])]
    return {str(k): evidence(rows, {i: v[:k] for i, v in rank.items()}, suite) for k in (1, 2, 3, 5)}


def paired(rows, new, old, suite):
    totals = Counter()
    for r in rows:
        if not r["targets"]:
            continue
        a, b = [evidence([r], shown, suite) for shown in (new, old)]
        totals.update(gain=int(a["hit"] > b["hit"]), loss=int(a["hit"] < b["hit"]),
                      both=int(bool(a["hit"] and b["hit"])), neither=int(not a["hit"] and not b["hit"]),
                      extra_delta=a["extra"] - b["extra"])
    return dict(totals)


def main():
    """Reproduce the frozen routing, including the then-current second-epoch INT8 threshold."""
    profile_replay.verified()
    spec = verify_freeze()
    old = spec["models"]["old-instinct-2b-int8"]
    key = ("instinct-2b-int8", old["model"]["sha256"])
    require(policy.rule._SHOW[key] == .10 and old["cuts"]["original"] == .20, "unregistered threshold change")
    with patch.dict(policy.rule._SHOW, {key: old["cuts"]["original"]}):
        audit_routes(spec)


def audit_routes(spec):
    compare = load(OUT / "comparison.json")
    require(profile_replay.matches(policy.rule.__file__, spec["decision_sha256"])
            and compare["frozen_sha256"] == file_sha(LOCK), "frozen rules changed")
    for name, digest in compare["results_sha256"].items():
        require(file_sha(OUT / name) == digest, f"changed report {name}")
    dev = policy.dev_rows()
    groups = fixtures(INPUTS)
    audit = dict(frozen_sha256=file_sha(LOCK), comparison_sha256=file_sha(OUT / "comparison.json"),
                 replay_registration=profile_replay.REPLAY_SHA, models={}, peers={})
    for suite in ("locomo", "lme", "pmb"):
        rows = groups[suite]
        audit["peers"][suite] = {p: {str(k): evidence(rows, {r["key"]:r["peers"][p][:k] for r in rows}, suite)
                                    for k in (1, 2, 3, 5)} for p in rows[0]["peers"]}
    for name, arm in spec["models"].items():
        profile = name.removeprefix("old-")
        cut = arm["cuts"].get("primary", .2)
        digest = arm["model"]["sha256"]
        d = load(DEV / (name + ".json"))
        checked = Counter()
        for g, rows in dev.items():
            with policy.threshold(cut):
                expected = {r["key"]: policy.decide(r, d["scores"][g][r["key"]]) for r in rows}
            for r in rows:
                require(expected[r["key"]] == routed(r, d["scores"][g][r["key"]], profile, digest), "dev dispatch")
            checked[g] = len(rows)
        extra = {}
        for suite, rows in groups.items():
            raw = load(OUT / "evaluation" / name / (suite + ".json"))
            shown = raw["results"][str(cut)]["shown"]
            for r in rows:
                require(shown[r["key"]] == routed(r, raw["logits"][r["key"]], profile, digest)[0], "profile drift")
            checked[suite] = len(rows)
            if suite in audit["peers"]:
                extra[suite] = dict(stage=stage(rows, shown, suite), ranked=fixed(rows, raw["logits"], suite))
                if not name.startswith("old-"):
                    old = load(OUT / "evaluation" / ("old-" + profile) / (suite + ".json"))
                    extra[suite]["paired"] = paired(rows, shown, old["results"]["0.2"]["shown"], suite)
        audit["models"][name] = dict(routes=checked, threshold=cut, public=extra)
    cache(OUT / "audit.json", audit)
    for run in set(RUN.values()):
        results = {p: compare["models"][p] for p in PROFILES if RUN[p] == run}
        cache(RUNS / run / "results/regression-20261218.json",
              dict(results=results, frozen_sha256=file_sha(LOCK), audit_sha256=file_sha(OUT / "audit.json"),
                   comparison_sha256=file_sha(OUT / "comparison.json")))
    print("ROUTES AND RESULTS VERIFIED", file_sha(OUT / "audit.json"))


if __name__ == "__main__":
    main()
