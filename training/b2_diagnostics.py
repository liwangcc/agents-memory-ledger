"""Replay the locked B2 development selection on CPU. No held-out questions or model loads."""
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import product
import math
from pathlib import Path

import scenario_4060 as local
import scenario_pipeline as flow
from scenario_keywords import load, require, save
from scenario_report import diagnostic
from v4_data import file_sha

RUN = flow.ROOT / "training/runs/judge-q3r-0.6b-20261214-b2-4060-1"
LOCK_SHA = "0743acc9b83b43604656afaa6dafd29cd1430b02f90b1932a7e2de93ccaaae53"


def matrix_contrasts(rows, receipt, scores):
    """Each labeled YES × NO combination within one question or one scene-local fact."""
    queries, facts = defaultdict(list), defaultdict(list)
    for row in rows:
        key = row["key"]
        scene, _ = key.split("/")
        for doc in row["docs"]:
            fid = doc["key"]
            cell = (fid in row["targets"], fid in receipt[key]["full"], scores[key][fid])
            queries[key].append(cell)
            facts[scene, fid].append(cell)

    def compare(groups):
        out = Counter(correct=0, both=0, neither=0, reverse=0, higher=0, tie=0, lower=0,
                      comparisons=0, groups=0)
        for cells in groups.values():
            yes = [c for c in cells if c[0]]
            no = [c for c in cells if not c[0]]
            out["groups"] += int(bool(yes and no))
            for (_, a, x), (_, b, y) in product(yes, no):
                out["comparisons"] += 1
                out[{(True, False): "correct", (True, True): "both",
                     (False, False): "neither", (False, True): "reverse"}[a, b]] += 1
                out["higher" if x > y else "tie" if x == y else "lower"] += 1
        return dict(out)

    return dict(by_question=compare(queries), by_fact=compare(facts))


def summarize(rows, receipt, values, metadata=None):
    """The top-five and all-full views have different denominators. Pointers never count as full."""
    counts, missed = defaultdict(Counter), []
    for row in rows:
        key, t, ok = row["key"], set(row["targets"]), set(row.get("ok", []))
        ans = receipt[key]
        full, top, ptr = set(ans["full"]), set(ans["full"][:5]), set(ans["pointers"])
        bad, badptr = full - t - ok, ptr - t - ok
        docs = {d["key"]: d for d in row["docs"]}
        require(len(full) == len(ans["full"]) and len(ptr) == len(ans["pointers"]) and
                not full & ptr and not t & ok and full | ptr <= docs.keys(), "invalid receipt")
        lang, tags = (key.split("|")[1], []) if metadata is None else metadata[key]
        slices = ["all", "lang/" + lang, "multi" if len(t) > 1 else "single" if t else "zero"]
        slices.extend("tag/" + x for x in tags)
        summary = dict(rows=1, positive=int(bool(t)), multi=int(len(t) > 1), targets=len(t),
                       H=int(bool(t & top)), M=int(len(t) > 1 and t <= top), W=len(bad), U=len(t & full),
                       E=int(t <= top and not bad), Z=int(not t and bool(bad)),
                       Zany=int(not t and bool(bad or badptr)), all_found=int(bool(t) and t <= top),
                       wrong_pointer=len(badptr), target_pointer=len(t & ptr), allowed=len(ok & full),
                       allowed_pointer=len(ok & ptr), pointer_only=int(not full and bool(ptr)),
                       silent=int(not full and not ptr), missing_at5=len(t - top))
        for name in slices:
            counts[name].update(summary)
        for fid in sorted(t - top):
            doc = docs.get(fid)
            loc = "tail" if fid in full else "pointer" if fid in ptr else "absent"
            item = dict(key=key, target=fid, location=loc, reason="not_a_candidate")
            if doc:
                strict = values[key][fid]
                prob = flow.s.rule.probability(strict, doc["words"], doc["rank"] == 0)
                base = fid in row["base"]
                cutoff = flow.s.rule.KEEP if base else flow.s.rule.ADD
                eligible = base or (row["ask"] and doc["addable"])
                reason = ("excluded" if not eligible else "below_threshold" if prob < cutoff
                          else "tail" if fid in full else "cap")
                item.update(strict=strict, p=prob, rank=doc["rank"] + 1, cos=doc["cos"], base=base,
                            addable=doc["addable"], words=doc["words"], reason=reason)
            missed.append(item)
    totals = counts["all"]
    denom = totals["U"] + totals["W"]
    totals["target_share_excluding_allowed"] = totals["U"] / denom if denom else None
    totals["target_recall_full"] = totals["U"] / totals["targets"] if totals["targets"] else None
    return dict(slices={name: dict(c) for name, c in counts.items()}, missed=missed,
                missed_by_reason=dict(Counter(x["reason"] for x in missed)))


def old_detail(labels, scores, baseline):
    groups = {0: [], 1: []}
    for key, y in labels.items():
        if key.startswith("lib_"):
            v = scores[key]
            loss = math.log1p(math.exp((1 - 2*y) * v))
            ref = math.log1p(math.exp((1 - 2*y) * baseline[key]))
            groups[y].append((loss, ref, key, v))
    require(tuple(map(len, groups.values())) == (2505, 87), "wrong old dev")
    out = {}
    for y, rows in groups.items():
        total = math.fsum(x[0] for x in rows)
        out["positive" if y else "negative"] = dict(
            n=len(rows), errors=sum((v >= 0) != y for _, _, _, v in rows), mean_loss=total/len(rows),
            total_loss=total, excess_over_live=total-math.fsum(x[1] for x in rows),
            largest_increases=[dict(key=k, strict=v, live_strict=baseline[k], increase=a-b)
                               for a, b, k, v in sorted(rows, key=lambda x: x[1]-x[0])[:10] if a > b])
    out["loss"] = math.fsum(x[0] for g in groups.values() for x in g) / 2592
    return out


def replay(run):
    # Replay the December 14 run against its own labels and lock. The current
    # training freeze must still agree on every input to the dev diagnostics.
    archived = flow.B2 / "selection-lock-4060.json"
    require(file_sha(archived) == LOCK_SHA, "unexpected lock")
    lock = load(archived)
    current = flow.verify_lock()
    for key in ("live_j", "live_s", "live_sha256", "c68_pair_ids", "policy", "scorer"):
        require(current[key] == lock[key], f"changed diagnostic input {key}")
    manifest = flow.verify_run(run, lock, lock_path=archived)
    sel = run / "selection"
    verdict = load(sel / "selection.json")
    require(verdict["lock_sha256"] == LOCK_SHA and
            verdict["manifest_sha256"] == file_sha(run / "manifest.json"), "changed run")
    j, s = flow.questions(lock["inputs"]["registration"])
    meta = {row["scenario_id"] + "/" + q["query_id"]: (q["lang"], q["tags"])
            for row in flow.metrics.manuscript(flow.SEALED, lock["inputs"]["registration"]["seal"])
            for q in row["queries"]}
    tasks, _ = flow.s.v2.sealed(flow.s.v2.REVIEWED)
    live_path = flow.s.WORK / "live-dev.json"
    require(file_sha(live_path) == load(local.LOCAL)["baseline_sha256"], "changed LIVE")
    live = load(live_path)
    live_s = load(local.BUDGET)
    live_j = {r["key"]: {d["key"]: d["A"] for d in r["docs"]} for r in j}
    orig_j = {r["key"]: r["A"] for r in j}
    orig_s = live_s["receipts"]
    samples = load(run / "epoch-1/internal.json")["scores"]
    labels = {r["id"]: r["y"] for r in samples if not r["id"].startswith("scenario-v1/")}
    require(len(labels) == 2932 and labels.keys() == live["scores"].keys(), "dev inventory mismatch")

    def analyze(jvals, svals, internal, jm, sm, jr, sr, c):
        require(flow.s.j_metrics(j, jvals) == (jm, jr) and flow.metrics.s_metrics(s, svals) == (sm, sr)
                and internal.keys() == labels.keys() and flow.s.contrast(tasks, internal) == c
                and c["pair_ids_sha256"] == lock["c68_pair_ids"], "development receipt mismatch")
        jres, sres = summarize(j, jr, jvals), summarize(s, sr, svals, meta)
        for res, expected in ((jres, jm), (sres, sm)):
            require(all(res["slices"]["all"][k] == v for k, v in expected.items()), "metric drift")
        return dict(jdev=jres, sdev=sres, contrast=c, matrix=matrix_contrasts(s, sr, svals),
                    old=old_detail(labels, internal, live["scores"]),
                    j_vs_live=diagnostic(j, orig_j, jr, jvals), s_vs_live=diagnostic(s, orig_s, sr, svals))

    baseline = analyze(live_j, live_s["scores"], live["scores"], lock["live_j"], lock["live_s"],
                       orig_j, orig_s, live["contrast"])
    epochs = []
    for entry, result in zip(manifest["checkpoints"], verdict["results"], strict=True):
        epoch = entry["epoch"]
        path = sel / f"epoch-{epoch}.json"
        require(file_sha(path) == result["detail_sha256"], "changed epoch detail")
        detail = load(path)
        require(result["epoch"] == epoch and result["adapter_sha256"] == detail["adapter_sha256"]
                == entry["files"]["adapter_model.safetensors"], "wrong epoch or adapter")
        data = analyze(detail["jdev"], detail["sdev"], detail["internal"], result["jdev"], result["sdev"],
                       detail["receipts"], detail["s_receipts"], result["contrast"])
        require(data["old"]["loss"] == result["old_loss"], "old loss mismatch")
        epochs.append(dict(epoch=epoch, **data, rejected_by=result["rejected_by"],
                           loss_minus_limit=result["old_loss"] - lock["policy"]["old_loss_max"]))
    records = deepcopy(verdict["results"])
    selected = flow.metrics.choose(records, lock["live_s"])
    require(records == verdict["results"] and selected == verdict["selected_epoch"] and
            verdict["status"] == ("FROZEN" if selected else "NO_CANDIDATE"), "selection mismatch")
    if selected:
        require(file_sha(sel / "candidate/adapter_model.safetensors") == verdict["adapter_sha256"]
                == records[selected-1]["adapter_sha256"], "wrong frozen model")
    else:
        require(not (sel / "candidate").exists(), "unexpected candidate")
    return dict(lock_sha256=LOCK_SHA, script_sha256=file_sha(Path(__file__)),
                selection_sha256=file_sha(sel / "selection.json"), live=baseline, epochs=epochs,
                status=verdict["status"], selected_epoch=selected)


if __name__ == "__main__":
    with local.local_recipe():
        report = replay(RUN)
    out = RUN / "selection/diagnosis.json"
    save(out, report)
    print(report["status"], report["selected_epoch"], file_sha(out))
