"""Replay frozen historical decisions with experimental pointers. Run from the project root."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import pointer_fallback as policy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src/agents_memory_ledger/engine/semantic"))
import judged_recall as rule

RUN = ROOT / "training/runs/judge-q3r-0.6b-20261214-2"
BASE = ROOT.parent / "hermes-optimization/vendor/models/qwen3-reranker-0.6b"
DATA = HERE / "results/task-v2"
RAW = DATA / "history-analysis-20261213/scores.json"
DEV = DATA / "history-review-20261214/dev_scores.json"
HISTORY = RUN / "results/gate-history-1797229103809908652.json"
SERVICE = RUN / "results/gate-service-1797229653411337700.json"
OUT = DATA / "pointer-fallback-20261214"
LOCK = ROOT / "training/recall/task-v2/pointer-fallback-20261214.lock.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    print("Saved", path, flush=True)


def inputs():
    raw, dev, gate = read(RAW), read(DEV), read(HISTORY)
    if not (raw["rule"] == digest(Path(rule.__file__)) and raw["A"] == gate["baseline_sha256"]
            and dev["adapter"] == gate["candidate_sha256"] and raw["device"] == dev["device"]):
        raise ValueError("incompatible score caches")
    return raw["rows"], dev, gate


def decision(row, scores, receipt):
    docs = row["docs"]
    if set(scores) != {d["key"] for d in docs} or len(scores) != len(docs):
        raise ValueError("score coverage")
    facts = [dict(fact_id=d["key"], cos=d["cos"], rank=d["rank"], strict=scores[d["key"]]) for d in docs]
    words = {d["key"] for d in docs if d["words"]}
    addable = {d["key"] for d in docs if d["addable"]}.__contains__
    base, ask = row["base"], row["ask"]
    full, ptr = rule.decide(facts, base, words, ask, .55, 7, addable)
    if receipt != dict(full=full, pointers=ptr):
        raise ValueError(f"baseline replay mismatch at {row['key']}")
    return facts, base, words, ask, addable, full, ptr


def classify(fid, targets, allowed):
    return "target" if fid in targets else "allowed" if fid in allowed else "noise"


def replay(rows, scores, gate, arm, *, control=None, **options):
    counts, events = Counter(), []
    for row in rows:
        key = row["key"]
        values = scores[key] if arm == "R" else {d["key"]: d["A"] for d in row["docs"]}
        args = decision(row, values, gate["records"][int(arm == "R")][key])
        facts, base, words, ask, addable, full, ptr = args
        top = policy.top_two(rule, facts, base, words, addable) if ask else []
        ids = [f["fact_id"] for f in top]
        if control:
            floor, lexical = control
            extra = [f["fact_id"] for f in top if policy.eligible(rule, f, addable)
                     and f["fact_id"] not in full + ptr and f["strict"] >= floor
                     and (not lexical or f["fact_id"] in words)][:rule.POINTERS - len(ptr)]
            branch = "control"
        else:
            branch, extra = policy.supplement(rule, *args, **options)
        wanted, allowed = set(row["targets"]), set(row["ok"])
        before = set(full + ptr)
        after = before | set(extra)
        if (len(ptr + extra) > rule.POINTERS or len(after) != len(before) + len(extra)
                or not set(extra) <= set(ids)):
            raise ValueError("append-only invariant failed")
        counts["queries"] += 1
        counts["targets"] += len(wanted)
        counts["target_full"] += len(wanted.intersection(full))
        counts["noise_full"] += len(set(full) - wanted - allowed)
        counts["negative"] += not wanted
        counts["multi"] += len(wanted) > 1
        counts["empty"] += not before
        counts["changed"] += bool(extra)
        counts["empty_to_target"] += not before and bool(wanted.intersection(extra))
        counts["negative_disturbed"] += not wanted and bool(set(extra) - allowed)
        counts["changed_with_full"] += bool(full and extra)
        counts["all_full"] += len(wanted) > 1 and wanted.issubset(full)
        for pos, fid in enumerate(ids, 1):
            if fid in wanted and fid not in full:
                counts[f"rank{pos}_ptr" if fid in ptr else f"rank{pos}_missing"] += 1
                counts[f"rank{pos}_rescued"] += fid in extra
        old_hit = bool(wanted.intersection(gate["records"][0][key]["full"][:5]))
        hit = bool(wanted.intersection(full[:5]))
        counts["hit5"] += hit
        for label, shown, pointers in [("before", before, ptr), ("after", after, ptr + extra)]:
            counts[f"{label}_any"] += bool(wanted & shown)
            counts[f"{label}_multi_complete"] += len(wanted) > 1 and wanted <= shown
            counts[f"{label}_missed"] += len(wanted - shown)
            if old_hit and not hit:
                counts[f"{label}_lost_hit5"] += 1
                counts[f"{label}_lost_hit5_empty"] += not shown
                counts[f"{label}_lost_hit5_visible"] += bool(wanted & shown)
            for fid in pointers:
                counts[f"{label}_" + classify(fid, wanted, allowed)] += 1
        for fid in extra:
            result = classify(fid, wanted, allowed)
            counts["added_" + result] += 1
            counts[branch + "_" + result] += 1
            if not control:
                events.append(dict(key=key, id=fid, branch=branch, result=result, pos=ids.index(fid) + 1,
                                   old_full=full, old_pointers=ptr, lost_hit5=old_hit and not hit))
    return dict(counts=dict(counts), additions=events)


def development():
    rows, dev, gate = inputs()
    rows = [r for r in rows if r["group"] == "dev"]
    if len(rows) != 258 or set(dev["jdev"]) != {r["key"] for r in rows}:
        raise ValueError("invalid J-dev coverage")
    report = {}
    for arm in ("A", "R"):
        def evaluate(**kwargs):
            return replay(rows, dev["jdev"], gate, arm, **kwargs)

        controls = {}
        for name, cutoff, lexical in [("top2", -float("inf"), False), ("strict_2.5", -2.5, False),
                                       ("strict_3.5", -3.5, False), ("strict_4.5", -4.5, False),
                                       ("word_2.5", -2.5, True), ("word_4.5", -4.5, True)]:
            controls[name] = evaluate(control=(cutoff, lexical))["counts"]
        for name, value in [("floor", -3.5), ("floor", -4.5), ("gap", .04), ("gap", .06),
                            ("cos", .48), ("cos", .52)]:
            controls[f"{name}_{value}"] = evaluate(**{name: value})["counts"]
        report[arm] = dict(**evaluate(), controls=controls)
    return report


def lock_data():
    files = (RAW, DEV, HISTORY, SERVICE, Path(rule.__file__), Path(policy.__file__))
    return dict(files={p.name: digest(p) for p in files},
                rule=dict(strict=policy.STRICT, cos=policy.COS, gap=policy.GAP, max_total=rule.POINTERS),
                evaluation="J-dev exploratory. Fixed pair + empty solo on both A and R. "
                           "No new unrelated pointers, no displacement. Count allowed separately. "
                           "J-H, J-T and isolated service are regression checks only.")


def verify():
    if read(LOCK) != lock_data():
        raise ValueError("experiment inputs or rule changed")
    return digest(LOCK)


def collect(out):
    lock = verify()
    import judge
    import task_gate as gate

    cached, dev, _ = inputs()
    meta = gate.candidate(RUN)
    judge.check_base(BASE)
    if meta["adapter_sha256"] != dev["adapter"] or meta["prompt_sha256"] != judge.train.prompt_hashes("v4"):
        raise ValueError("adapter or prompt mismatch")
    archive = {r["key"]: r for r in cached if r["group"] != "dev"}
    rows = [r for r in judge.cases(gate.RACE)[0] if r["group"] != "dev"]
    if len(rows) != 396 or set(archive) != {r["key"] for r in rows}:
        raise ValueError("history coverage")
    for row in rows:
        old = archive[row["key"]]
        if (any(row[k] != old[k] for k in ("group", "targets", "ok", "ask", "base"))
                or any(d[k] != prev[k] for d, prev in zip(row["docs"], old["docs"], strict=True)
                       for k in ("key", "words", "addable", "rank", "cos"))):
            raise ValueError(f"feature mismatch at {row['key']}")
    device = judge.torch.cuda.get_device_name()
    print("Scoring", len(rows), "queries on", device, flush=True)
    score = judge.scorer(BASE, RUN, unmerged=True)
    values = {}
    for i, row in enumerate(rows, 1):
        docs = row["docs"]
        logits = score(row["q"], [d["doc"] for d in docs])
        values[row["key"]] = {d["key"]: float(s) for d, s in zip(docs, logits, strict=True)}
        if i % 100 == 0:
            print(i, "queries", flush=True)
    write(out / "held_scores.json", dict(lock=lock, adapter=dev["adapter"], device=device,
                                        versions=judge.train.versions(), scores=values))


def historical(out):
    lock = verify()
    cached, dev, gate = inputs()
    held = read(out / "held_scores.json")
    rows = [r for r in cached if r["group"] != "dev"]
    if (held["lock"] != lock or held["adapter"] != dev["adapter"] or held["device"] != dev["device"]
            or len(rows) != 396 or {r["key"] for r in rows} != set(held["scores"])):
        raise ValueError("incompatible held scores")
    result = dict(lock=lock, held_sha256=digest(out / "held_scores.json"))
    for group in ("test", "tasks"):
        subset = [r for r in rows if r["group"] == group]
        result[group] = {arm: replay(subset, held["scores"], gate, arm) for arm in ("A", "R")}
    return result


def diagnose(out):
    """Describe original top-two omissions, never search other parameters on history."""
    lock = verify()
    cached, dev, gate = inputs()
    history = read(out / "history.json")
    if history["lock"] != lock or digest(out / "held_scores.json") != history["held_sha256"]:
        raise ValueError("replay inputs changed")
    scores = {**read(out / "held_scores.json")["scores"], **dev["jdev"]}
    result = {"dev": [], "held": []}
    leaders = {"dev": Counter(), "held": Counter()}
    for row in cached:
        k = row["key"]
        old, orig = [data[k] for data in gate["records"]]
        args = decision(row, scores[k], orig)
        facts, base, words, ask, addable, full, ptr = args
        if not ask:
            continue
        targets, ok = set(row["targets"]), set(row["ok"])
        _, added = policy.supplement(rule, *args)
        top = policy.top_two(rule, facts, base, words, addable)
        group = "dev" if row["group"] == "dev" else "held"
        for index, f in enumerate(top, 1):
            fid, s = f["fact_id"], f["strict"]
            if fid in full + ptr:
                continue
            higher = [d for d in facts if d["strict"] > s]
            ties = sum(d["strict"] == s for d in facts)
            if (not higher and ties == 1 and len(ptr) < rule.POINTERS and policy.eligible(rule, f, addable)):
                leaders[group][f"rank{index}_" + classify(fid, targets, ok)] += 1
                leaders[group]["no_target_query"] += not targets
            if fid not in targets:
                continue
            result[group].append(dict(
                key=k, id=fid, pos=index, strict=s, cos=f["cos"], cos_pos=f["rank"] + 1,
                words=fid in words, strict_higher=len(higher), strict_tied_including_self=ties,
                noise_higher=sum(d["fact_id"] not in targets | ok for d in higher),
                multi=len(targets) > 1, empty=not (full or ptr), old_full=fid in old["full"],
                old_ptr=fid in old["pointers"], addable=addable(fid), room=rule.POINTERS - len(ptr),
                added=fid in added))
    return result, leaders


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dev", "freeze", "collect", "history", "diagnose"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.mode == "dev":
        write(args.out / "dev.json", development())
    elif args.mode == "freeze":
        if development() != read(args.out / "dev.json"):
            raise ValueError("dev result mismatch")
        write(LOCK, lock_data())
    elif args.mode == "collect":
        collect(args.out)
    elif args.mode == "diagnose":
        omissions, leaders = diagnose(args.out)
        write(args.out / "omissions.json", omissions)
        write(args.out / "strict_leaders.json", leaders)
    else:
        write(args.out / "history.json", historical(args.out))
