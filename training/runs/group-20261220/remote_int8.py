"""Make the minimal offline export, then run the user-authorized INT8 replacement on the 3080."""
from pathlib import Path
import platform
import sys
from unittest.mock import patch
import zipfile

from choose import ROOT, HERE, OUT, FROZEN, load, record, sha, selected
import score_group
import evaluate_20261218 as evaluation
from score_20261218 import fingerprint, policy, require

sys.path.insert(0, str(HERE.parent / "rerank-cross-20261219"))
import common

BUNDLE = HERE / "work/transfer"
HISTORY = policy.OUT / "evaluation/old-instinct-2b-int8/history.json"
DEVICE = "NVIDIA GeForce RTX 3080"
FREEZE = "b6070d87daec7aa43a1fd26650aadfa97457a1318daa83a01e5365ffa64faf76"


def export():
    import shutil
    require(sha(FROZEN) == FREEZE, "freeze")
    winner = selected()
    history, _ = evaluation.historical()
    require(fingerprint(history) == load(HISTORY)["signature"]["inputs_sha256"], "history")
    dev = policy.dev_rows()["J"][:12]
    scores = OUT / "calibration-int8.json"
    require(sha(scores) == load(FROZEN)["profiles"]["int8"]["calibration_sha256"], "dev scores")
    ref = load(scores)["scores"]["J"]
    sample = [dict(q=r["q"], docs=[d["doc"] for d in r["docs"]], expected=ref[r["key"]]) for r in dev]
    public = {stage: common.rows(stage) for stage in ("fixed", "wide")}
    for stage, rows in public.items():
        require(set(rows) == {"locomo", "lme"}, "public suites")
        for batch in rows.values():
            require(all(set(r) == {"qid", "q", "docs"} for r in batch), "unexpected fields")
    BUNDLE.mkdir(parents=True, exist_ok=False)
    for name, data in {**public, "history": history, "sample": sample}.items():
        record(BUNDLE / (name + ".json"), data)
    sem = policy.SOURCE / "engine/semantic"
    files = [FROZEN, OUT / "selected.json", OUT / "plan.json", ROOT / winner["path"], HISTORY,
             common.PLAN, Path(common.__file__), common.OUT / "pools/fixed.json", common.OUT / "pools/wide.json",
             HERE / "remote_int8.py", HERE / "score_group.py", HERE / "choose.py", HERE / "plan.py"]
    files += [sem / (k + ".py") for k in ("managed_server", "instinct", "wide_judge", "reranker_prompt")]
    files += [ROOT / "training" / (k + ".py") for k in (
        "scenario_keywords", "task_recall", "v4_data", "new_fit", "new_recall", "scenario_data",
        "scenario_fit", "scenario_train", "profile_replay", "train", "keeping/lora", "recall_20261218",
        "score_20261218", "recall_policy_20261218", "evaluate_20261218")]
    files += [policy.SOURCE / (k + ".py") for k in ("__init__", "deciding", "keeping", "user_input")]
    files += [ROOT / "benchmarks/judge.py", sem / "judged_recall.py"]
    for src in sorted(set(files)):
        dest = BUNDLE / src.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.name == "score_20261218.py":
            # The exported helper alone checks the new device. Keep the locked scoring loop byte-identical.
            original = src.read_bytes()
            old = b"NVIDIA GeForce RTX 4060 Laptop GPU"
            require(original.count(old) == 1, "device check changed")
            dest.write_bytes(original.replace(old, DEVICE.encode()))
        else:
            shutil.copyfile(src, dest)
    manifest = {p.relative_to(BUNDLE).as_posix(): sha(p) for p in sorted(BUNDLE.rglob("*")) if p.is_file()}
    record(BUNDLE / "transfer.json", manifest)
    with zipfile.ZipFile(BUNDLE.parent / "int8-3080.zip", "x", zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for name in [*manifest, "transfer.json"]:
            z.write(BUNDLE / name, name)
    print("transfer", sha(BUNDLE / "transfer.json"), "zip", sha(BUNDLE.parent / "int8-3080.zip"))


def remote(action, base):
    import torch
    import transformers
    import tokenizers
    import judge
    import recall_20261218
    for name, digest in load(ROOT / "transfer.json").items():
        require(sha(ROOT / name) == digest, name)
    require(sha(FROZEN) == FREEZE and torch.cuda.get_device_name() == DEVICE, "freeze or device")
    winner = selected()
    recall_20261218.BASE_2B = Path(base)
    recall_20261218.check_instinct()
    history = load(ROOT / "history.json")
    require(fingerprint(history) == load(HISTORY)["signature"]["inputs_sha256"], "historical inputs")
    for stage in ("fixed", "wide"):
        pools = load(common.OUT / "pools" / (stage + ".json"))
        pools = pools.get("pools", pools)
        for suite, batch in load(ROOT / (stage + ".json")).items():
            require({r["qid"]: [k for k, _ in r["docs"]] for r in batch} == pools[suite], "candidate order")
    if action == "check":
        read = score_group.scorer("instinct-2b-int8", dict(path=winner["path"], sha256=winner["sha256"], selection=True))
        pairs = [(x, y) for r in load(ROOT / "sample.json")
                 for x, y in zip(read(r["q"], r["docs"]), r["expected"], strict=True)][:100]
        require(len(pairs) == 100, "dev sample")
        check = dict(device=DEVICE, python=platform.python_version(), torch=torch.__version__,
                     transformers=transformers.__version__, tokenizers=tokenizers.__version__,
                     transfer=sha(ROOT / "transfer.json"), frozen=FREEZE, n=len(pairs),
                     abs_max=max(abs(x-y) for x,y in pairs), identical=sum(x == y for x,y in pairs),
                     sign_flips=sum((x >= 0) != (y >= 0) for x,y in pairs), pairs=pairs)
        print({k: v for k, v in check.items() if k != "pairs"})
        record(OUT / "check-3080.json", check)
        return
    require(load(OUT / "check-3080.json")["transfer"] == sha(ROOT / "transfer.json"), "unchecked export")
    (ROOT / "started").touch(exist_ok=False)
    # Reuse the original loops with only the pre-extracted inputs. No other fixture suites leave the source PC.
    with patch.object(common, "rows", lambda stage: load(ROOT / (stage + ".json"))), \
            patch.object(evaluation, "historical", lambda: (history, None)):
        score_group.main("public", "int8")


if __name__ == "__main__":
    if sys.argv[1:] == ["export"]:
        export()
    elif len(sys.argv) == 3 and sys.argv[1] in ("check", "run"):
        remote(*sys.argv[1:])
    else:
        raise SystemExit("use export, check BASE, or run BASE")
