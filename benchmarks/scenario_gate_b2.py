"""B2 gates. Use only a frozen B2 selection. Keep custodian inputs and traces outside the repo."""
import argparse
from pathlib import Path
import sys
import time

import scenario_gate as gate
import scenario_pipeline as flow
from scenario_b2 import choose, s_metrics
from scenario_keywords import ROOT, SPEC, load, require, save
from scenario_select import contrast, j_metrics, loss_old, DEV
from task_recall import sealed, REVIEWED
from v4_data import check_base, file_sha


def candidate(run):
    from types import SimpleNamespace
    lock = flow.verify_lock()
    meta = flow.verify_run(run, lock)
    dst = run / "selection"
    receipt = load(dst / "selection.json")
    require(receipt["status"] == "FROZEN" and receipt["lock_sha256"] == file_sha(flow.LOCK)
            and receipt["manifest_sha256"] == file_sha(run / "manifest.json"), "no frozen B2 candidate")
    results = receipt["results"]
    j = load(DEV)
    features = load(flow.FEATURES)["features"]
    rows, _ = sealed(REVIEWED)
    for r, rec in zip(results, meta["checkpoints"], strict=True):
        path = dst / ("epoch-%s.json" % rec["epoch"])
        require(file_sha(path) == r["detail_sha256"], "changed selection detail")
        detail = load(path)
        internal = load(run / ("epoch-%s" % rec["epoch"]) / "internal.json")
        dev = [SimpleNamespace(key=d["id"], target=d["y"]) for d in internal["scores"]]
        jm, jr = j_metrics(j, detail["jdev"])
        sm, sr = s_metrics(features, detail["sdev"])
        require(detail["adapter_sha256"] == r["adapter_sha256"] == rec["files"]["adapter_model.safetensors"]
                and rec["epoch"] == r["epoch"] and (jm, jr, sm, sr) ==
                (r["jdev"], detail["receipts"], r["sdev"], detail["s_receipts"])
                and contrast(rows, detail["internal"]) == r["contrast"]
                and loss_old(dev, detail["internal"]) == r["old_loss"], "selection evidence mismatch")
    e = choose(results, lock["live_s"])
    require(e and e == receipt["selected_epoch"], "wrong selected epoch")
    for f in ("adapter_model.safetensors", "adapter_config.json"):
        require(file_sha(dst / "candidate" / f) == meta["checkpoints"][e-1]["files"][f], "candidate drift")
    require(receipt["adapter_sha256"] == results[e-1]["adapter_sha256"], "wrong frozen SHA")
    return dst / "candidate", receipt["adapter_sha256"]


def private(path):
    return path and not path.resolve().is_relative_to(ROOT.resolve())


def blind(args, adapter):
    from types import SimpleNamespace
    import run
    from scenario_data import read_lines, validate
    from scenario_isolate import verify_isolation
    require(all(private(p) for p in (args.blind, args.isolation, args.output)) and
            args.blind_sha and args.isolation_sha, "custodian must use external paths and frozen digests")
    rows = list(read_lines(args.blind, args.blind_sha))
    validate(rows, "blind")
    extra = flow.SEALED / "rows.jsonl"
    digest = load(flow.SEALED / "manifest.json")["files"]["rows.jsonl"]
    verify_isolation(args.isolation, args.isolation_sha, {"blind": args.blind_sha}, args.embedding,
                     extra=[(extra, digest)])
    fixtures = {f"scene-{i:04}": gate.blind_fixture(r) for i, r in enumerate(rows)}
    reports = {}
    for name, fixture in fixtures.items():
        reports[name] = []
        for path in (gate.LIVE / "adapter.safetensors", adapter):
            opts = SimpleNamespace(fixture=Path(name), repeats=gate.ROUNDS, semantic_python=args.semantic_python,
                                   embedding_model=args.embedding, reranker_model=args.base,
                                   reranker_adapter=path, reminder_adapter=gate.KEEP)
            reports[name].append(run.measure(opts, fixture, gate.digest(fixture)))
    result = gate.service_table(fixtures, reports, blind=True)
    result.update(embedding_sha256=file_sha(args.embedding / "pytorch_model.bin"),
                  blind_sha256=args.blind_sha, isolation_sha256=args.isolation_sha, protected_sha256=digest)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = ("history", "service", "blind", "controls")
    p.add_argument("mode", choices=(*modes, "summary"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--embedding", type=Path)
    p.add_argument("--semantic-python", type=Path, default=Path(sys.executable))
    p.add_argument("--output", type=Path)
    for name in ("blind", "isolation"):
        p.add_argument("--" + name, type=Path)
        p.add_argument("--" + name + "-sha")
    for k in modes:
        p.add_argument("--" + k + "-report", nargs=2)
    args = p.parse_args()
    check_base(args.base)
    adapter, digest = candidate(args.run)
    common = dict(policy="scenario-v1-b2", candidate_sha256=digest, baseline_sha256=gate.LEGACY_SHA,
                  keep_sha256=file_sha(gate.KEEP / "adapter_model.safetensors"),
                  keep_config_sha256=file_sha(gate.KEEP / "adapter_config.json"),
                  lock_sha256=file_sha(flow.LOCK), script_sha256=file_sha(Path(__file__)),
                  evaluation_seed=0, decision_sha256=file_sha(SPEC / "decision.md"),
                  selection_sha256=file_sha(args.run / "selection/selection.json"))
    if args.mode == "summary":
        loaded, sources = {}, {}
        for k in modes:
            arg = getattr(args, k + "_report")
            if not arg:
                continue
            path, expected = Path(arg[0]), arg[1]
            require(file_sha(path) == expected, "changed result")
            record = load(path)
            require(record["mode"] == k and all(record[key] == v for key, v in common.items()), "wrong result")
            loaded[k], sources[k] = record, expected
        require({"history", "service"} <= loaded.keys(), "incomplete regressions")
        if "controls" in loaded:
            require(loaded["controls"]["service_sha256"] == sources["service"], "wrong controls")
        if "blind" in loaded:
            require(loaded["blind"]["embedding_sha256"] == loaded["service"]["embedding_sha256"]
                    and loaded["blind"]["protected_sha256"] ==
                    load(flow.SEALED / "manifest.json")["files"]["rows.jsonl"], "wrong blind isolation")
        report = dict(**gate.verdict(**loaded), sources=sources)
    else:
        if args.mode in {"blind", "service"}:
            require(args.embedding and file_sha(args.embedding / "pytorch_model.bin") ==
                    load(flow.FEATURES)["embedding"]["pytorch_model.bin"], "wrong embeddings")
        if args.mode == "history":
            report = gate.historical(args.base, adapter)
        elif args.mode == "controls":
            report = gate.controls(args, adapter)
        elif args.mode == "blind":
            report = blind(args, adapter)
        else:
            report = gate.services(args, adapter)
        report["status"] = "FAIL" if report["problems"] else "REGRESSION_OK"
    report.update(mode=args.mode, **common)
    path = args.output or args.run / "results" / f"gate-{args.mode}-scenario-b2-{time.time_ns()}.json"
    save(path, report)
    print(path, file_sha(path), report["status"], report["problems"])
    return int(report["status"] in {"FAIL", "INCOMPLETE"})


if __name__ == "__main__":
    sys.exit(main())
