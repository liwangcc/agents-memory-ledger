"""Freeze B1 budgets before training, then select from development receipts alone."""
import argparse
from collections import Counter
from dataclasses import replace
from fractions import Fraction
import gc
import json
import math
from pathlib import Path
import shutil
import sys

from scenario_keywords import ROOT, WORK, SPEC, B1, SOURCE, load, require, save
from profile_replay import current_files
from scenario_train import LOCK, EXTRA, fingerprint, check_lock, encoded
import task_recall as v2
from v4_data import LEGACY_SHA, file_sha, row_hashes

sys.path[:0] = [str(ROOT / "benchmarks"), str(SOURCE / "engine/semantic")]
import judged_recall as rule

BASE = ROOT.parent / "hermes-optimization/vendor/models/qwen3-reranker-0.6b"
LIVE = ROOT / "models/recall-lora"
DEV = WORK / "jdev.json"
VER = {"torch": "2.9.1+cu128", "transformers": "4.57.6", "peft": "0.18.1"}
POLICY = dict(old_loss_max=0.022136876917047194, wrong_full_max=25, c68_threshold=0,
              score="4/10 exact + 3/10 multi + 3/10 C68", ties=["H", "-W", "-L", "-epoch"])


def extract():
    # Offline package preparation only. Subsequent scoring opens only the hash-bound J-dev slice.
    old = load(SPEC / "step1-audit.json")["sha256"]
    path = ROOT / "benchmarks/results/task-v2/history-analysis-20261213/scores.json"
    lib = v2.RACE / "pack/stores.json"
    require(file_sha(path) == old[path.relative_to(ROOT).as_posix()]
            and file_sha(lib) == old["recall-race/pack/stores.json"], "changed probe pack")
    stores = load(lib)
    lookup = {"|".join(q[x] for x in ("set", "lang", "qid")): (q["q"], store)
              for store in stores.values() for q in store["queries"]}
    result = []
    for r in load(path)["rows"]:
        if r["group"] != "dev":
            continue
        r["q"], store = lookup[r["key"]]
        facts = {f["key"]: f for f in store["facts"]}
        for d in r["docs"]:
            f = facts[d["key"]]
            d["doc"] = f["content"] + "\nKeywords: " + ", ".join(f["keywords"])
            del d["C"]
        result.append(r)
    require(len(result) == 258 and sum(len(r["docs"]) for r in result) == 2521, "incomplete J-dev")
    for r in result:
        r.pop("C", None)
    save(DEV, result)
    print(file_sha(DEV))


def j_metrics(rows, scores):
    total = Counter()
    trace = {}
    for r in rows:
        k = r["key"]
        facts = [dict(fact_id=d["key"], rank=d["rank"], cos=d["cos"], strict=scores[k][d["key"]])
                 for d in r["docs"]]
        require(all(math.isfinite(f["strict"]) for f in facts), "invalid strict")
        allowed = {d["key"] for d in r["docs"] if d["addable"]}
        words = {d["key"] for d in r["docs"] if d["words"]}
        shown, ptr = rule.decide(facts, r["base"], words, r["ask"], .55, 7, allowed.__contains__)
        t, s = set(r["targets"]), set(shown[:5])
        bad = set(shown) - t - set(r["ok"])
        trace[k] = dict(full=shown, pointers=ptr)
        total.update(H=int(bool(t & s)), W=len(bad), Z=int(not t and bool(bad)), E=int(t <= s and not bad),
                     M=int(len(t) > 1 and t <= s), multi=int(len(t) > 1), positive=int(bool(t)),
                     U=len(t.intersection(shown)), rows=1, wrong_pointer=len(set(ptr)-t-set(r["ok"])))
    require((total["rows"], total["positive"], total["multi"]) == (258, 135, 21), "wrong J-dev inventory")
    return dict(total), trace


def contrast(rows, values):
    by_label = {1: {}, 0: {}}
    for row in rows:
        if row["split"] == "dev":
            for field in v2.LABELS:
                by_label[v2.target(row, field)][row[field]] = (row, field)
    ids, counts = [], Counter(correct=0, both=0, neither=0, reverse=0)
    for q in sorted(by_label[1].keys() & by_label[0].keys()):
        (a, pos_field), (b, neg_field) = by_label[1][q], by_label[0][q]
        require(a["id"] != b["id"] and a["group"] == b["group"], "unpaired dev contrast")
        pos, neg = f"task-v2/{a['id']}/{pos_field}", f"task-v2/{b['id']}/{neg_field}"
        ids.append([pos, neg])
        x, y = values[pos], values[neg]
        require(math.isfinite(x) and math.isfinite(y), "nonfinite contrast")
        counts[{(True, False): "correct", (True, True): "both", (False, False): "neither",
                (False, True): "reverse"}[x >= 0, y >= 0]] += 1
    require(len(ids) == 68, "expected 68 contrasts")
    return dict(**counts, false_positive=counts["both"] + counts["reverse"], pair_ids_sha256=v2.sha(v2.lines(ids)))


def loss_old(dev, scores):
    old = [x for x in dev if x.key.startswith("lib_")]
    require(len(old) == 2592 and sum(x.target for x in old) == 87, "wrong old dev")
    return math.fsum(math.log1p(math.exp((1-2*x.target)*scores[x.key])) for x in old)/len(old)


def choose(records, budget):
    require([x["epoch"] for x in records] == [1, 2, 3], "incomplete checkpoints")
    eligible = []
    for r in records:
        j, c = r["jdev"], r["contrast"]
        reasons = []
        require(math.isfinite(r["old_loss"]) and r["old_loss"] >= 0, "invalid loss")
        if r["old_loss"] > POLICY["old_loss_max"]:
            reasons.append("old_dev_loss")
        if j["W"] > POLICY["wrong_full_max"]:
            reasons.append("J-dev noise")
        if c["false_positive"] > budget:
            reasons.append("C68 noise")
        score = (4*Fraction(j["E"], 258) + 3*Fraction(j["M"], 21) + 3*Fraction(c["correct"], 68))/10
        r.update(score=float(score), score_fraction=str(score), rejected_by=reasons)
        if not reasons:
            eligible.append((score, j["H"], -j["W"], -r["old_loss"], -r["epoch"]))
    return -max(eligible)[-1] if eligible else None


def environment():
    import train as t
    meta = dict(device=t.torch.cuda.get_device_name(), versions=t.versions())
    require(meta["device"] == "NVIDIA GeForce RTX 4060 Laptop GPU" and meta["versions"] == {
        "torch": "2.15.0", "transformers": "5.24.0", "peft": "0.22.0"}, "wrong scoring environment")
    return meta


def score_dev(base, path, answers, dev, jdev=None):
    import train as t
    import judge
    model = t.lora.load_base(base)
    if path == LIVE:
        model = judge.legacy_adapter(model, path)
    else:
        model = t.PeftModel.from_pretrained(model, path, local_files_only=True)
    scores = {r.key: float(v) for r, v in zip(dev, t.score(model, answers, dev, 16), strict=True)}
    require(len(scores) == len(dev) and all(map(math.isfinite, scores.values())), "invalid dev output")
    del model
    gc.collect()
    t.torch.cuda.empty_cache()
    if jdev is None:
        return scores
    read = judge.scorer(base, path, unmerged=True)
    values = {}
    for r in jdev:
        docs = r["docs"]
        gaps = read(r["q"], [d["doc"] for d in docs])
        values[r["key"]] = {d["key"]: float(v) for d, v in zip(docs, gaps, strict=True)}
    del read
    gc.collect()
    t.torch.cuda.empty_cache()
    return scores, values


def trainer_hashes():
    files = list(EXTRA[:2]) + ["training/train.py", "training/keeping/lora.py", "training/v4_data.py",
                               "training/history_review.py", "training/task_recall.py",
                               "training/recall/task-v2/reviewed/rows.jsonl",
                               "training/recall/task-v2/reviewed/audit.json",
                               "src/agents_memory_ledger/engine/semantic/reranker_prompt.py"]
    return {name: file_sha(ROOT / name) for name in files}


def local_hashes():
    paths = [Path(__file__), ROOT / "benchmarks/judge.py", Path(rule.__file__),
             SPEC / "decision.md", B1 / "audit.json", B1 / "service-keywords.jsonl", DEV]
    return {p.relative_to(ROOT).as_posix(): file_sha(p) for p in paths}


def baseline_inputs(source, data, rows):
    """Reproduce the original LIVE fingerprint, changing only the 168 corrected targets back."""
    keys = {f"task-v2/{r['id']}/no" for r in rows if v2.target(r, "no")}
    original = [replace(x, target=0) if x.key in keys else x for x in data]
    return dict(fingerprint(source), encoded_rows_sha256=row_hashes(original))


def freeze(trainer):
    import train as t
    require(not LOCK.exists(), "existing lock")
    t.set_seed(0)
    env = environment()
    audit = load(B1 / "audit.json")
    ans, data, source, _ = encoded(BASE, audit["outputs"]["v2-keywords.jsonl"])
    rows, _ = v2.sealed(v2.REVIEWED)
    j = load(DEV)
    require(all(r["group"] == "dev" for r in j), "non-development feature")
    js, _ = j_metrics(j, {r["key"]: {d["key"]: d["A"] for d in r["docs"]} for r in j})
    require((js["H"], js["W"], js["M"], js["E"]) == (119, 25, 14, 216), "LIVE mismatch")
    baseline = WORK / "live-dev.json"
    if baseline.exists():
        prior = load(B1 / "selection-lock.json")
        receipt = load(baseline)
        require(file_sha(baseline) == prior["baseline_sha256"] and receipt["environment"] == env
                and receipt["live_sha256"] == LEGACY_SHA and receipt["jdev"] == js
                and prior["inputs"] == baseline_inputs(source, data, rows) and prior["policy"] == POLICY,
                "cannot reuse earlier baseline")
        c = contrast(rows, receipt["scores"])
        require(c == receipt["contrast"] == prior["c68"], "contrast mismatch")
    else:
        scores = score_dev(BASE, LIVE, ans, [r for r in data if r.dev])
        c = contrast(rows, scores)
        save(baseline, dict(environment=env, live_sha256=LEGACY_SHA, scores=scores, contrast=c, jdev=js))
    local = trainer == "4060"
    lock = dict(stage="b1", scorer=env, trainer_files=trainer_hashes(), local_files=local_hashes(),
                inputs=fingerprint(source), policy=POLICY, seed=0, live=js, c68=c,
                trainer_versions=env["versions"] if local else VER,
                trainer_device=env["device"] if local else "NVIDIA GeForce RTX 3080",
                reference_versions=VER, fallback_reason="3080 SSH authentication unavailable" if local else None,
                live_sha256=LEGACY_SHA, baseline_sha256=file_sha(baseline), jdev_sha256=file_sha(DEV))
    save(LOCK, lock)
    print(json.dumps(lock, indent=2))


def select(run):
    import train as t
    t.set_seed(0)
    lock = load(LOCK)
    require(environment() == lock["scorer"] and lock["policy"] == POLICY
            and current_files(lock["local_files"]) == local_hashes()
            and file_sha(WORK / "live-dev.json") == lock["baseline_sha256"], "selection inputs changed")
    meta = load(run / "manifest.json")
    require(meta["status"] == "awaiting_selection" and meta["lock_sha256"] == file_sha(LOCK)
            and meta["versions"] == lock["trainer_versions"] and meta["gpu"] == lock["trainer_device"]
            and meta["seed"] == 0 and meta["prompt_sha256"] == t.prompt_hashes("v4"),
            "not a verified B1 run")
    ans, data, source, _ = encoded(BASE, lock["inputs"]["keyword_sha256"])
    check_lock(lock, source)
    check_lock(lock, meta["data"])
    dev = [x for x in data if x.dev]
    rows, _ = v2.sealed(v2.REVIEWED)
    j = load(DEV)
    require(all(r["group"] == "dev" for r in j), "only J-dev allowed")
    records = []
    dst = run / "selection"
    dst.mkdir(exist_ok=False)
    for entry in meta["checkpoints"]:
        e = entry["epoch"]
        folder = run / f"epoch-{e}"
        for file, digest in entry["files"].items():
            require(file_sha(folder / file) == digest, f"changed checkpoint {e}/{file}")
        proof = entry["consistency"]
        sha = entry["files"]["adapter_model.safetensors"]
        require(proof["passed"] and proof["n"] == 100 and 0 <= proof["max_absolute_difference"] <= .001
                and proof["adapter_sha256"] == sha, "wrong same-host check")
        values, jvals = score_dev(BASE, folder, ans, dev, j)
        metrics, receipts = j_metrics(j, jvals)
        c = contrast(rows, values)
        require(c["pair_ids_sha256"] == lock["c68"]["pair_ids_sha256"], "contrast drift")
        ref = load(folder / "internal.json")["reference"]
        diff = max(abs(values[x["id"]]-x["score"]) for x in ref)
        flips = sum((values[x["id"]] >= 0) != (x["score"] >= 0) for x in ref)
        detail = dst / f"epoch-{e}.json"
        save(detail, dict(adapter_sha256=sha, internal=values, jdev=jvals, receipts=receipts))
        records.append(dict(epoch=e, old_loss=loss_old(dev, values), contrast=c, jdev=metrics, adapter_sha256=sha,
                            cross_host_max=diff, cross_host_flips=flips, detail_sha256=file_sha(detail)))
        print(records[-1], flush=True)
    best = choose(records, lock["c68"]["false_positive"])
    report = dict(selected_epoch=best, status="FROZEN" if best else "NO_CANDIDATE", results=records,
                  lock_sha256=file_sha(LOCK), manifest_sha256=file_sha(run / "manifest.json"))
    if best:
        src, target = run / f"epoch-{best}", dst / "candidate"
        target.mkdir()
        for file in ("adapter_model.safetensors", "adapter_config.json"):
            shutil.copyfile(src / file, target / file)
        report["adapter_sha256"] = file_sha(target / "adapter_model.safetensors")
        require(report["adapter_sha256"] == records[best-1]["adapter_sha256"], "frozen adapter differs")
    save(dst / "selection.json", report)
    print(report["status"], best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("extract", "freeze", "select"))
    p.add_argument("--run", type=Path)
    p.add_argument("--trainer", choices=("3080", "4060"), default="3080")
    args = p.parse_args()
    if args.mode == "extract":
        extract()
    elif args.mode == "freeze":
        freeze(args.trainer)
    else:
        select(args.run.resolve())
