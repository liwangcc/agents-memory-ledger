"""B2 projection, pre-training lock, exact package, independent scoring and checkpoint proof."""
from __future__ import annotations

import argparse
import inspect
from pathlib import Path
import shutil
import zipfile

import scenario_3080 as b1
import scenario_b2 as metrics
import scenario_fit as fit
import scenario_select as s
from profile_replay import current_files, matches
from scenario_keywords import ROOT, SPEC, load, put, require, save
from scenario_seal import expand
from task_recall import lines, sha
from v4_data import LEGACY_SHA, file_sha

B2, LOCK = fit.B2, fit.LOCK
SEALED, FEATURES = B2 / "sealed", B2 / "features.json"
BUDGET = B2 / "live.json"
PREVIOUS = SPEC / "stage-b1-20261218.json"
POLICY = dict(old_loss_max=s.POLICY["old_loss_max"], j_wrong_max=25, s_wrong_max="LIVE",
              score="(J.E + J.M + S.E + S.M) / 4", ties=s.POLICY["ties"], contrast="diagnostic")
EXTRA = (ROOT / "training/scenario_fit.py", ROOT / "training/scenario_data.py", fit.PAIRS, LOCK)


def rel(f):
    return f.relative_to(ROOT).as_posix()


def project(digest):
    """Only export pairs to the training host. No reasons, packet maps or gate inputs."""
    split = {}
    for part in ("train", "dev"):
        for key, q, doc, y in expand(SEALED, digest, part):
            require(key not in split, "duplicate pair")
            split[key] = dict(key=key, q=q, doc=doc, y=y, split=part)
    rows = []
    for row in metrics.manuscript(SEALED, digest):
        for p in row["pairs"]:
            key = "/".join(("scenario-v1", row["scenario_id"], p["query_id"], p["fact_id"]))
            rows.append(split.pop(key))
    require(not split and len(rows) == 3000, "wrong expansion")
    require(lines(rows) == projection(digest), "sealed expansion mismatch")
    put(fit.PAIRS, lines(rows))
    print(file_sha(fit.PAIRS))


def projection(digest):
    """Rebind labels, rendered documents and partitions without needing jsonschema on WSL."""
    from scenario_data import matrix
    manifest = SEALED / "manifest.json"
    require(file_sha(manifest) == digest, "wrong seal")
    meta = load(manifest)
    require(meta["version"] == "scenario-v1" and meta["purpose"] == "training"
            and meta["split_seed"] == 0 and meta["encoding"]["count"] == 3000, "wrong training scope")
    for name in ("split.json", "rows.jsonl", "reviews.jsonl"):
        require(file_sha(SEALED / name) == meta["files"][name], "changed seal evidence")
    plan = load(SEALED / "split.json")
    result = []
    for key, q, doc, p in matrix(metrics.manuscript(SEALED, digest)):
        require(p["label"] in ("YES", "NO"), "unresolved cell")
        result.append(dict(key="scenario-v1/" + "/".join(key), q=q, doc=doc,
                           y=int(p["label"] == "YES"), split=plan[key[0]]["split"]))
    return lines(result)


def verify_prior():
    prev = load(PREVIOUS)
    expected = current_files(prev["files"])
    require(prev["dataset_sha256"] == s.v2.REVIEWED_SHA, "wrong task-v2 revision")
    for name in ("training/scenario_train.py", "training/scenario_select.py", "training/scenario_data.py",
                 "training/scenario_b2.py", "training/scenario_3080.py", "training/scenario_seal.py",
                 "benchmarks/scenario_gate.py", rel(b1.LOCK), rel(s.DEV), rel(SPEC / "decision.md")):
        require(file_sha(ROOT / name) == expected[name], f"frozen file changed: {name}")
    require(inspect.getsource(fit.train_fresh) ==
            inspect.getsource(b1.training.train_fresh).replace('variant="b1"', 'variant="b2"'), "optimizer drift")
    prior = load(b1.LOCK)
    require(s.trainer_hashes() == prior["trainer_files"] and s.local_hashes() == current_files(prior["local_files"])
            and s.POLICY == prior["policy"] and prior["live_sha256"] == LEGACY_SHA ==
            file_sha(s.LIVE / "adapter.safetensors"), "B1 drift")
    return prior


def files():
    paths = [Path(__file__), FEATURES, BUDGET, SEALED / "manifest.json", PREVIOUS, b1.LOCK,
             ROOT / "benchmarks/scenario_gate.py", ROOT / "benchmarks/scenario_gate_b2.py"]
    paths.extend(ROOT / "training" / f"scenario_{n}.py" for n in
                 ("b2", "features", "revision", "isolate", "seal", "3080"))
    return {rel(p): file_sha(p) for p in paths} | s.local_hashes()


def check_questions(items, expected):
    seen = set()
    for r in items:
        scene, qid = r["key"].split("/")
        require(r["key"] not in seen and r["ask"] and 3 <= len(r["docs"]) <= 5, "bad S question")
        seen.add(r["key"])
        targets = set()
        for d in r["docs"]:
            key = "/".join(("scenario-v1", scene, qid, d["key"]))
            x = expected.pop(key)
            require((x["doc"], x["q"]) == (d["doc"], r["q"]), "S input drift")
            if x["y"]:
                targets.add(d["key"])
        require(set(r["targets"]) == targets and len(targets) == len(r["targets"]), "S label drift")
    require(not expected, "missing S pairs")


def questions(reg):
    from scenario_data import read_lines
    require(sha(projection(reg["seal"])) == reg["pairs_sha256"], "projection not bound to seal")
    record = load(FEATURES)
    require(record["seal"] == reg["seal"] and record["live"] == LEGACY_SHA
            and matches(ROOT / "training/scenario_features.py", record["script_sha256"])
            and matches(ROOT / "benchmarks/run.py", record["run_sha256"]), "feature provenance")
    items = record["features"]
    check_questions(items, {r["key"]: r for r in read_lines(fit.PAIRS, reg["pairs_sha256"]) if r["split"] == "dev"})
    require(metrics.s_metrics(items, record["service_live"])[1] == record["one_hop"], "service replay drift")
    j = load(s.DEV)
    require(len(j) == 258 and all(r["group"] == "dev" for r in j), "wrong J-dev")
    return j, items


def freeze(digest, pair_sha, feature_sha):
    import train
    import judge
    prior = verify_prior()
    require(not LOCK.exists() and file_sha(SEALED / "manifest.json") == digest and file_sha(FEATURES) == feature_sha,
            "changed input or previous lock")
    train.set_seed(0)
    env = s.environment()
    require(env == prior["scorer"], "different scoring environment")
    reg = dict(seal=digest, b1=prior["inputs"], pairs_sha256=pair_sha,
               encoding=load(SEALED / "manifest.json")["encoding"])
    _, _, info, _ = fit.material(s.BASE, reg)
    j, scene = questions(reg)
    live_j = s.j_metrics(j, {r["key"]: {d["key"]: d["A"] for d in r["docs"]} for r in j})[0]
    require(live_j == prior["live"] and live_j["W"] == 25, "J budget drift")
    score = judge.scorer(s.BASE, s.LIVE, unmerged=True)
    vals = {}
    for r in scene:
        docs = r["docs"]
        gaps = score(r["q"], [d["doc"] for d in docs])
        vals[r["key"]] = {d["key"]: float(g) for d, g in zip(docs, gaps, strict=True)}
    live_s, shown = metrics.s_metrics(scene, vals)
    save(BUDGET, dict(scores=vals, receipts=shown, totals=live_s, live=LEGACY_SHA, features_sha256=feature_sha))
    trainer = prior["trainer_files"] | {rel(p): file_sha(p) for p in EXTRA[:2]}
    save(LOCK, dict(stage="b2", policy=POLICY, seed=0, scorer=env, inputs=info, live_j=live_j, live_s=live_s,
                    local_files=files(), trainer_files=trainer, trainer_device=prior["trainer_device"],
                    trainer_versions=prior["trainer_versions"], live_sha256=LEGACY_SHA,
                    b1_reference="NO_CANDIDATE", c68_pair_ids=prior["c68"]["pair_ids_sha256"]))
    print(file_sha(LOCK), live_s, info["schedule"])


def verify_lock():
    lock = load(LOCK)
    prior = verify_prior()
    require(lock["stage"] == "b2" and lock["policy"] == POLICY and current_files(lock["local_files"]) == files()
            and lock["live_j"] == prior["live"] and lock["inputs"]["registration"]["b1"] == prior["inputs"]
            and lock["trainer_device"] == prior["trainer_device"] and lock["trainer_versions"] == prior["trainer_versions"]
            and lock["live_sha256"] == LEGACY_SHA and lock["seed"] == 0, "B2 lock drift")
    for name, digest in lock["trainer_files"].items():
        require(file_sha(ROOT / name) == digest, "trainer changed")
    reg = lock["inputs"]["registration"]
    require(file_sha(SEALED / "manifest.json") == reg["seal"] and file_sha(fit.PAIRS) == reg["pairs_sha256"],
            "changed training data")
    _, scene = questions(reg)
    budget = load(BUDGET)
    require(metrics.s_metrics(scene, budget["scores"])[0] == budget["totals"] == lock["live_s"],
            "changed S budget")
    return lock


def package(dest):
    lock = verify_lock()
    require(file_sha(b1.PACKAGE) == load(PREVIOUS)["package_sha256"],
            "wrong base package")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(b1.PACKAGE) as src:
        require(not set(src.namelist()).intersection(map(rel, EXTRA)), "package collision")
        with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED) as z:
            for key in src.namelist():
                z.writestr(key, src.read(key))
            for p in EXTRA:
                z.write(p, rel(p))
        with zipfile.ZipFile(dest) as z:
            require(set(z.namelist()) == set(src.namelist()) | set(map(rel, EXTRA))
                    and all(z.read(name) == src.read(name) for name in src.namelist())
                    and all(z.read(rel(p)) == p.read_bytes() for p in EXTRA)
                    and all(sha(z.read(k)) == v for k, v in lock["trainer_files"].items()), "package drift")
    print(file_sha(dest), file_sha(LOCK))


def verify_run(run, lock, *, lock_path=None):
    meta = load(run / "manifest.json")
    require(meta["variant"] == "b2" and meta["recipe"] == "judge-scenario-v1"
            and meta["status"] == "awaiting_selection" and meta["lock_sha256"] == file_sha(lock_path or LOCK)
            and meta["versions"] == lock["trainer_versions"] and meta["gpu"] == lock["trainer_device"]
            and meta["seed"] == 0 and meta["data"] == lock["inputs"] and meta["base_sha256"] == fit.BASE_SHA
            and [x["epoch"] for x in meta["checkpoints"]] == [1, 2, 3], "not an official B2 run")
    for entry in meta["checkpoints"]:
        folder = run / ("epoch-%s" % entry["epoch"])
        require(set(entry["files"]) == {"adapter_model.safetensors", "adapter_config.json", "internal.json"},
                "missing checkpoint file")
        for f, digest in entry["files"].items():
            require(file_sha(folder / f) == digest, "checkpoint changed")
        proof = entry["consistency"]
        require(proof["passed"] and proof["n"] == 100 and 0 <= proof["max_absolute_difference"] <= .001
                and proof["adapter_sha256"] == entry["files"]["adapter_model.safetensors"], "same-host check")
    return meta


def select(run):
    import train
    train.set_seed(0)
    lock = verify_lock()
    meta = verify_run(run, lock)
    require(s.environment() == lock["scorer"] and train.prompt_hashes("v4") == meta["prompt_sha256"], "scorer drift")
    ans, data, _, _ = fit.checked(s.BASE, lock)
    # Keep the exact 2,932 B1 dev rows in their original batches. Score S by question.
    dev = [x for x in data if x.dev and not x.key.startswith("scenario-v1/")]
    require(len(dev) == 2932, "old dev inventory")
    rows, _ = s.v2.sealed(s.v2.REVIEWED)
    j, scene = questions(lock["inputs"]["registration"])
    dst = run / "selection"
    dst.mkdir(exist_ok=False)
    records = []
    for entry in meta["checkpoints"]:
        e = entry["epoch"]
        folder = run / f"epoch-{e}"
        values, all_scores = s.score_dev(s.BASE, folder, ans, dev, j + scene)
        jvals = {r["key"]: all_scores.pop(r["key"]) for r in j}
        jm, jr = s.j_metrics(j, jvals)
        sm, sr = metrics.s_metrics(scene, all_scores)
        contrast = s.contrast(rows, values)
        require(contrast["pair_ids_sha256"] == lock["c68_pair_ids"], "C68 drift")
        ref = load(folder / "internal.json")["reference"]
        require(len(ref) == 100, "wrong reference length")
        diff = max(abs(values[x["id"]]-x["score"]) for x in ref)
        flips = sum((values[x["id"]] >= 0) != (x["score"] >= 0) for x in ref)
        adapter = entry["files"]["adapter_model.safetensors"]
        path = dst / f"epoch-{e}.json"
        save(path, dict(adapter_sha256=adapter, internal=values, jdev=jvals, receipts=jr,
                        sdev=all_scores, s_receipts=sr))
        records.append(dict(epoch=e, old_loss=s.loss_old(dev, values), jdev=jm, sdev=sm, contrast=contrast,
                            adapter_sha256=adapter, cross_host_max=diff, cross_host_flips=flips,
                            detail_sha256=file_sha(path)))
        print(records[-1], flush=True)
    best = metrics.choose(records, lock["live_s"])
    result = dict(selected_epoch=best, status="FROZEN" if best else "NO_CANDIDATE", results=records,
                  lock_sha256=file_sha(LOCK), manifest_sha256=file_sha(run / "manifest.json"))
    if best:
        folder = dst / "candidate"
        folder.mkdir()
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            shutil.copyfile(run / f"epoch-{best}" / name, folder / name)
        result["adapter_sha256"] = file_sha(folder / "adapter_model.safetensors")
        require(result["adapter_sha256"] == records[best-1]["adapter_sha256"], "wrong candidate")
    save(dst / "selection.json", result)
    print(result["status"], best, file_sha(dst / "selection.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="op", required=True)
    cmd.add_parser("project").add_argument("seal_sha")
    freeze_cmd = cmd.add_parser("freeze")
    for name in ("seal_sha", "pairs_sha", "features_sha"):
        freeze_cmd.add_argument(name)
    cmd.add_parser("package").add_argument("out", type=Path)
    cmd.add_parser("select").add_argument("run", type=Path)
    a = p.parse_args()
    if a.op == "project":
        project(a.seal_sha)
    elif a.op == "freeze":
        freeze(a.seal_sha, a.pairs_sha, a.features_sha)
    elif a.op == "package":
        package(a.out)
    else:
        select(a.run)
