"""Score each frozen LoRA through the local inference kernels, without opening a real store."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

import recall_policy_20261218 as policy
from recall_policy_20261218 import OUT, PROFILES, ROOT, RUNS, RUN, load, save, file_sha, require

LOCK = OUT / "frozen.json"
SEM = policy.SOURCE / "engine/semantic"
OLD = {"standard": ("recall-lora/adapter.safetensors",
                    "5cbe35ca4e4d38bc4dcbdfc607f1e7b8d12d59f9b73cde74e7eef1569e12bde8"),
       "2b": ("instinct-2b/adapter-24l-e2.safetensors",
              "3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2")}
DEV = OUT / "development"


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def artifact(profile, old=False):
    small = profile == "standard"
    if old:
        filename, digest = OLD["standard" if small else "2b"]
        file = ROOT / "models" / filename
        selection = None
    else:
        selection = policy.select_epoch(profile)
        e = selection["epoch"]
        filename = "adapter_model.safetensors" if small else "instinct.safetensors"
        file = RUNS / RUN[profile] / f"epoch-{e}" / filename
        digest = selection["epochs"][e-1]["files"][filename]
    require(file_sha(file) == digest, "artifact changed")
    return dict(path=file.relative_to(ROOT).as_posix(), sha256=digest, selection=selection)


def same_artifact(record, expected):
    """libm on Windows and Linux can differ by one ULP on a slice mean. All IDs and hashes stay exact."""
    import copy
    check = copy.deepcopy(record)
    if check.get("selection") and expected.get("selection"):
        for a, b in zip(check["selection"]["epochs"], expected["selection"]["epochs"], strict=True):
            for key, stats in a["stats"].items():
                other = b["stats"][key]["loss"]
                if abs(stats["loss"] - other) <= math.ulp(other):
                    stats["loss"] = other
    return check == expected


def scorer(profile, model):
    import torch
    import new_fit
    from recall_20261218 import BASE_2B
    small = profile == "standard"
    base = new_fit.BASE if small else BASE_2B
    path = ROOT / model["path"]
    require(file_sha(path) == model["sha256"], "wrong local weights")
    if small and model["selection"]:
        path = path.parent
    require(torch.cuda.get_device_name() == "NVIDIA GeForce RTX 4060 Laptop GPU", "wrong device")
    torch.cuda.reset_peak_memory_stats()
    require("managed_server" not in sys.modules, "one profile per clean process")
    with tempfile.TemporaryDirectory(prefix="judge-offline-") as work:
        os.environ.update(SEMANTIC_DB=str(Path(work) / "unused.sqlite"), SEMANTIC_STORE_ID="offline",
                          SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE=profile, SEMANTIC_LOG="",
                          SEMANTIC_JUDGE_MODEL=str(base), SEMANTIC_JUDGE_ADAPTER=str(path),
                          SEMANTIC_KEEP_ADAPTER="", SEMANTIC_KEEP_MODEL="")
        import managed_server as server
        import instinct
        additions = {} if small or not model["selection"] else {model["sha256"]: 24}
        with patch.dict(instinct._ADAPTERS, additions):
            server.load_judge()
        require(server.STATE["judge"] is not None and server.PROFILE == profile, "judge load failed")
        require(not Path(server.DB).exists(), "unexpected store access")
    def read(q, docs, reading="strict"):
        if not docs:
            return []
        scores = server.judge_scores(q, docs, reading)[reading]
        require(len(scores) == len(docs) and all(math.isfinite(x) for x in scores), "score failure")
        return scores

    return read


def score(rows, read):
    values = {}
    for i, r in enumerate(rows, 1):
        require(r["key"] not in values, "duplicate query")
        values[r["key"]] = read(r["q"], [d["doc"] for d in r["docs"]])
        if i % 200 == 0:
            print(i, "/", len(rows), flush=True)
    return values


def device_stats(start):
    import torch
    return dict(device=torch.cuda.get_device_name(), seconds=time.monotonic()-start,
                allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def develop(profile, old):
    require(not LOCK.exists(), "the development phase is over")
    start = time.monotonic()
    model = artifact(profile, old)
    name = ("old-" if old else "") + profile
    path = DEV / (name + ".json")
    require(not path.exists(), "development scores exist")
    groups = policy.dev_rows()
    read = scorer(profile, model)
    logits = {g: score(rows, read) for g, rows in groups.items()}
    save(path, dict(profile=profile, model=model, inputs=policy.DEV_HASH, scores=logits,
                    device=device_stats(start), scorer_sha256=file_sha(Path(__file__))))
    print("DEV SCORED", name, model["sha256"], flush=True)


def freeze():
    require(not LOCK.exists(), "already frozen")
    groups = policy.dev_rows()
    models, record = {}, {}
    for profile in PROFILES:
        files = {}
        for old in (True, False):
            name = ("old-" if old else "") + profile
            path = DEV / (name + ".json")
            raw = load(path)
            require(raw["inputs"] == policy.DEV_HASH and same_artifact(raw["model"], artifact(profile, old))
                    and raw["profile"] == profile, "dev result mismatch")
            files[name] = file_sha(path)
            if old:
                reference = {g: policy.metrics(rows, raw["scores"][g], .2) for g, rows in groups.items()}
                models[name] = dict(model=raw["model"], cuts=dict(original=.2))
                continue
            result = policy.calibrate(groups, raw["scores"])
            cuts = {k: result[k]["threshold"] for k in ("primary", "original", "quiet", "budget", "recall_floor")
                    if result[k] is not None}
            result["previous_same_profile"] = reference
            path = DEV / ("calibration-" + profile + ".json")
            if path.exists():
                require(load(path) == result, "calibration changed")
            else:
                save(path, result)
            models[name] = dict(model=raw["model"], cuts=cuts)
            record[profile] = dict(input_sha256=files, calibration_sha256=file_sha(path),
                                   matched=result["matched"], within_budget=result["within_budget"],
                                   epoch=raw["model"]["selection"]["epoch"], cuts=cuts)
            print("SELECT", profile, record[profile]["epoch"], cuts, result["matched"], flush=True)
    save(LOCK, dict(frozen_utc=datetime.now(timezone.utc).isoformat(), profiles=record, models=models,
                    dev_sha256=policy.DEV_HASH, policy_sha256=file_sha(Path(policy.__file__)),
                    decision_sha256=file_sha(Path(policy.rule.__file__)), scoring_sha256=file_sha(Path(__file__))))
    for folder in sorted(set(RUN.values())):
        selected = {p: r for p, r in record.items() if RUN[p] == folder}
        save(RUNS / folder / "selection-20261218.json", dict(frozen_sha256=file_sha(LOCK),
             selected_epoch=next(iter(selected.values()))["epoch"], profiles=selected))
    print("FROZEN", file_sha(LOCK), flush=True)


def verify_freeze():
    spec = load(LOCK)
    require(file_sha(Path(policy.__file__)) == spec["policy_sha256"], "policy drift")
    for profile in PROFILES:
        ref = spec["profiles"][profile]
        for name, sha in ref["input_sha256"].items():
            require(file_sha(DEV / (name + ".json")) == sha, "dev drift")
            require(same_artifact(spec["models"][name]["model"], artifact(profile, name.startswith("old-"))),
                    "weight drift")
        result = DEV / ("calibration-" + profile + ".json")
        require(file_sha(result) == ref["calibration_sha256"] and ref["cuts"] == spec["models"][profile]["cuts"]
                and all(load(result)[k]["threshold"] == v for k, v in ref["cuts"].items()), "calibration drift")
        sel = load(RUNS / RUN[profile] / "selection-20261218.json")
        require(sel["frozen_sha256"] == file_sha(LOCK) and sel["profiles"][profile] == ref, "selection drift")
    return spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="op", required=True)
    dev = sub.add_parser("dev")
    dev.add_argument("profile", choices=PROFILES)
    dev.add_argument("--old", action="store_true")
    sub.add_parser("freeze")
    sub.add_parser("verify")
    args = parser.parse_args()
    if args.op == "dev":
        develop(args.profile, args.old)
    elif args.op == "freeze":
        freeze()
    else:
        verify_freeze()
        print("VERIFIED", file_sha(LOCK))
