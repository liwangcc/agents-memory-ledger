"""Versioned scenario-v1 acceptance. Legacy benchmark entrypoints remain unchanged."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "src"), str(HERE)]
from scenario_keywords import B1, SERVICE_SCHEMA, SPEC, TASKS, load, require, save, sealed
from scenario_train import check_lock
from scenario_3080 import LOCK, bind
from task_recall import RACE, sha
from v4_data import LEGACY_SHA, check_base, file_sha

LIVE = ROOT / "models/recall-lora"
KEEP = ROOT / "models/keep-lora"
POLICY = "scenario-v1"
ROUNDS = 3


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode())


def candidate(folder):
    bind()
    from scenario_select import choose, local_hashes, current_files, POLICY as selection_policy
    lock = load(LOCK)
    manifest = folder / "manifest.json"
    meta = load(manifest)
    dst = folder / "selection"
    selection = load(dst / "selection.json")
    require(selection["status"] == "FROZEN" and meta["recipe"] == "judge-scenario-v1"
            and meta["gpu"] == lock["trainer_device"] and meta["versions"] == lock["trainer_versions"]
            and meta["status"] == "awaiting_selection" and meta["variant"] == "b1"
            and meta["lock_sha256"] == selection["lock_sha256"] == file_sha(LOCK)
            and file_sha(manifest) == selection["manifest_sha256"], "missing frozen selection")
    require(lock["policy"] == selection_policy and local_hashes() == current_files(lock["local_files"]),
            "selection policy drift")
    check_lock(lock, meta["data"])
    e = selection["selected_epoch"]
    require(e in (1, 2, 3) and e == choose(selection["results"], lock["c68"]["false_positive"]),
            "not the selected checkpoint")
    rec = meta["checkpoints"][e-1]
    proof = rec["consistency"]
    key = "adapter_model.safetensors"
    require(rec["epoch"] == e and proof["passed"] and proof["n"] == 100
            and 0 <= proof["max_absolute_difference"] <= .001
            and proof["adapter_sha256"] == selection["adapter_sha256"] == rec["files"][key]
            == selection["results"][e-1]["adapter_sha256"], "checkpoint consistency")
    for name in (key, "adapter_config.json"):
        require(file_sha(dst / "candidate" / name) == rec["files"][name], "candidate drift")
    require(file_sha(LIVE / "adapter.safetensors") == LEGACY_SHA == lock["live_sha256"], "LIVE drift")
    return dst / "candidate", selection["adapter_sha256"]


def compare(row, old, new):
    """Full and top-5 recall are set metrics. Diagnose rank changes separately."""
    t, o = set(row["targets"]), set(row.get("ok", []))
    require(t.isdisjoint(o) and len(t) == len(row["targets"]) and len(o) == len(row.get("ok", [])),
            "invalid target labels")
    allowed = set(row["ids"])
    require(len(allowed) == len(row["ids"]), "duplicate candidate")
    metrics = []
    for result in (old, new):
        full, ptr = result["full"], result["pointers"]
        require(isinstance(full, list) and isinstance(ptr, list) and set(full + ptr) <= allowed
                and len(full + ptr) == len(set(full + ptr)), f"{row['key']}: invalid receipt")
        f, top, p = set(full), set(full[:5]), set(ptr)
        bad, other = f - t - o, p - t - o
        exact = t <= top and not bad
        metrics.append(dict(rows=1, positive=int(bool(t)), targets=len(t), multi=int(len(t) > 1),
                            H=int(bool(top & t)), W=len(bad), U=len(f & t), E=int(exact),
                            E_positive=int(bool(t) and exact), E_zero=int(not t and exact),
                            Z=int(not t and bool(bad)), Zany=int(not t and bool(bad | other)),
                            M=int(len(t) > 1 and t <= top), pointers_target=len(t & p),
                            pointers_allowed=len(o & p), pointers_wrong=len(other), allowed_full=len(f & o),
                            target_pointer_only=int(bool(t & p) and not t & f),
                            silent=int(not f and not p), positive_silent=int(bool(t) and not f and not p)))
    a, b = old["full"], new["full"]
    f, g, p, q = map(set, [a, b, old["pointers"], new["pointers"]])
    x, y = set(a[:5]), set(b[:5])
    loss = (t & x) - y
    shifts = []
    for k in sorted(t & x & y):
        if a.index(k) == b.index(k):
            continue
        before = set(b[:b.index(k)]) - set(a[:a.index(k)])
        shifts.append(dict(id=k, old=a.index(k)+1, new=b.index(k)+1,
                           target_ahead=sorted(before & t), allowed_ahead=sorted(before & o),
                           wrong_ahead=sorted(before-t-o)))
    changes = dict(lost_at5=loss, gained_at5=(t & y)-x, lost_full=(t & f)-g, gained_full=(t & g)-f,
                   to_tail=loss & g, to_pointer=(t & f & q), disappeared=(t & f)-g-q,
                   pointer_to_full=t & p & g, pointer_disappeared=(t & p)-g-q,
                   noise_added=g-f-t-o, noise_removed=f-g-t-o,
                   extra_pointers=q-p-f-t-o, noise_to_pointer=(q & f)-t-o)
    return dict(key=row["key"], targets=sorted(t), ok=sorted(o), before=old, after=new,
                metrics=metrics, rank_changes=shifts, **{k: sorted(v) for k, v in changes.items()})


def totals(details):
    require(details and len({d["key"] for d in details}) == len(details), "incomplete comparison")
    result = {}
    for index, name in enumerate(("live", "candidate")):
        c = Counter()
        for d in details:
            c.update(d["metrics"][index])
        result[name] = dict(c)
    result["delta"] = {k: v - result["live"][k] for k, v in result["candidate"].items()}
    for field in ("H", "M", "E"):
        result[field + "_lost"] = [d["key"] for d in details if d["metrics"][0][field] > d["metrics"][1][field]]
        result[field + "_gained"] = [d["key"] for d in details if d["metrics"][0][field] < d["metrics"][1][field]]
    return result


def tolerance(n):
    require(n > 0, "empty metric denominator")
    return 2 if n <= 100 else 3


def failures(summary, name):
    delta = summary["delta"]
    errors = [name + "/" + k for k in ("W", "Z", "Zany") if delta[k] > 0]
    if delta["H"] < -tolerance(summary["live"]["positive"]):
        errors.append(name + "/H")
    return errors


def history_table(rows, before, after):
    rows = [r for r in rows if r["group"] in ("test", "tasks")]
    ids = {r["key"] for r in rows}
    require(len(ids) == len(rows) == 396 and sum(r["group"] == "test" for r in rows) == 360
            and "task:T12" in ids and ids == set(before) == set(after), "wrong history set")
    detail = []
    for r in rows:
        k = r["key"]
        d = compare(dict(r, ids=[x["key"] for x in r["docs"]]), before[k], after[k])
        d["group"] = r["group"]
        detail.append(d)
    main = [d for d in detail if d["key"] != "task:T12"]
    h = totals([d for d in main if d["group"] == "test"])
    t = totals([d for d in main if d["group"] == "tasks"])
    all_main = totals(main)
    require((h["live"]["positive"], h["live"]["H"], t["live"]["targets"], t["live"]["U"],
             all_main["live"]["positive"], all_main["live"]["H"], all_main["live"]["multi"])
            == (165, 147, 24, 10, 188, 157, 16), "history baseline mismatch")
    errors = failures(all_main, "history")
    if h["delta"]["H"] < -3:
        errors.append("J-H/H")
    if t["delta"]["U"] < -2:
        errors.append("J-T/U")
    if all_main["delta"]["M"] < -tolerance(all_main["live"]["multi"]):
        errors.append("history/M")
    return dict(main=all_main, jh=h, jt_without_t12=t, all_including_t12=totals(detail),
                jt=totals([d for d in detail if d["group"] == "tasks"]), problems=errors, details=detail)


def historical(base, adapter):
    import judge
    rows, _ = judge.cases(RACE)
    stats, details = [], []
    for folder in (LIVE, adapter):
        trace = {}
        stats.append(judge.evaluate(base, folder, rows, unmerged=True, details=trace))
        details.append({r["key"]: trace[r["key"]] for r in rows if r["group"] != "dev"})
    report = history_table(rows, *details)
    after = stats[1]
    report.update(raw=stats, fixture_sha256=digest(rows), legacy_thresholds=dict(
        hit5=after["test"]["hit5"] >= 148, wrong=after["test"]["wrong_full_answerable"] <= 97,
        noise=after["test"]["noise_rows"] <= 81, tasks=after["tasks"]["targets_in_full"] >= 12))
    return report


def task_fixture():
    audit = load(B1 / "audit.json")
    require(file_sha(TASKS) == audit["task_fixture_sha256"], "changed service fixture")
    rows = load(TASKS)
    name = "service-keywords.jsonl"
    aliases = sealed(rows, B1 / name, audit["outputs"][name], SERVICE_SCHEMA)
    facts, queries = [], []
    for row in rows:
        k = row["id"]
        facts.append(dict(id=k, title=aliases[k]["title"], content=row["fact"], keywords=aliases[k]["keywords"]))
        for label in ("applies", "out_of_scope"):
            queries.append(dict(id=k+"-"+label, text=row[label], targets=[k] if label == "applies" else []))
    return dict(facts=facts, queries=queries, source="person")


def blind_fixture(row):
    from scenario_data import targets
    t = targets(row)
    facts = [dict(id=f["fact_id"], content=f["content"], title=f["title"], keywords=f["keywords"])
             for f in row["facts"]]
    queries = [dict(id=q["query_id"], text=q["text"], targets=sorted(t[q["query_id"]])) for q in row["queries"]]
    return dict(facts=facts, queries=queries, source="person")


def service_rows(name, fixture, reports):
    import run
    require(len(reports) == 2, "missing model receipt")
    ids = [f["id"] for f in fixture["facts"]]
    for report in reports:
        sem = report["semantic"]
        require(sem["device"].startswith("cuda") and sem["judge_loaded"] and sem["reminder_loaded"],
                "missing GPU model")
        require(report["fixture_sha256"] == digest(fixture) and report["repeats"] == ROUNDS and
                report["summary"] == run.summarize(report["rows"], fixture, ROUNDS), "inconsistent service result")
    require(reports[0]["semantic"] == reports[1]["semantic"], "service mismatch")
    width = len(fixture["queries"])
    results = [[] for _ in range(ROUNDS)]
    for i, question in enumerate(fixture["queries"]):
        require(set(question["targets"]) <= set(ids), "invalid fixture target")
        q = dict(question, key=name + "/" + question["id"], ids=ids)
        for j in range(ROUNDS):
            pair = []
            for report in reports:
                r = report["rows"][j*width+i]
                require(len(r["shown"]) <= 5 and (not r["tail"] or len(r["shown"]) == 5), "bad top-5")
                pair.append(dict(full=r["shown"] + r["tail"], pointers=r["pointers"]))
            results[j].append(compare(q, *pair))
    return results


def service_table(fixtures, reports, blind=False):
    require(set(fixtures) == set(reports), "missing service reports")
    combined, parts, errors = [[] for _ in range(ROUNDS)], {}, []
    for name, fixture in fixtures.items():
        rows = service_rows(name, fixture, reports[name])
        parts[name] = [totals(part) for part in rows]
        for target, part in zip(combined, rows, strict=True):
            target.extend(part)
    rounds = [totals(x) for x in combined]
    for i, summary in enumerate(rounds, 1):
        if not blind:
            require((summary["live"]["rows"], summary["live"]["positive"]) == (133, 78), "wrong service set")
        group = ("blind" if blind else "service") + f"-{i}"
        errors += failures(summary, group)
        if blind and summary["delta"]["M"] < -tolerance(summary["live"]["multi"]):
            errors.append(group + "/M")
    return dict(rounds=rounds, parts=parts, details=combined, reports=reports, problems=errors)


def services(args, adapter):
    import run
    fixtures = {}
    blind = args.mode == "blind"
    if blind:
        from scenario_data import read_lines, validate
        from scenario_isolate import verify_isolation
        require(args.blind and args.blind_sha and args.isolation and args.isolation_sha, "missing private registry")
        require(not args.blind.resolve().is_relative_to(ROOT), "blind files must remain outside the repository")
        rows = list(read_lines(args.blind, args.blind_sha))
        validate(rows, "blind")
        verify_isolation(args.isolation, args.isolation_sha, {"blind": args.blind_sha}, args.embedding)
        fixtures = {f"scene-{i:04}": blind_fixture(r) for i, r in enumerate(rows)}
    else:
        fixtures = {name: load(HERE / (name + ".json")) for name in ("synthetic-semantic", "synthetic-two-hop")}
        fixtures["tasks"] = task_fixture()
    reports = {}
    for name, fixture in fixtures.items():
        reports[name] = []
        for path in (LIVE / "adapter.safetensors", adapter):
            opts = SimpleNamespace(fixture=Path(name), repeats=ROUNDS, semantic_python=args.semantic_python,
                                   embedding_model=args.embedding, reranker_model=args.base,
                                   reranker_adapter=path, reminder_adapter=KEEP)
            reports[name].append(run.measure(opts, fixture, digest(fixture)))
    result = service_table(fixtures, reports, blind)
    result.update(embedding_sha256=file_sha(args.embedding / "pytorch_model.bin"),
                  blind_sha256=args.blind_sha, isolation_sha256=args.isolation_sha)
    return result


def verdict(history, service, blind=None, controls=None):
    findings = history["problems"] + service["problems"]
    require(len(service["rounds"]) == ROUNDS, "missing service round")
    gains = {"history_M": history["main"]["delta"]["M"], "JT_U": history["jt_without_t12"]["delta"]["U"]}
    limits = {"history_M": tolerance(history["main"]["live"]["multi"]), "JT_U": 2}
    missing = []
    if blind is None:
        missing.append("blind")
    else:
        require(len(blind["rounds"]) == ROUNDS, "missing blind round")
        findings += blind["problems"]
        gains["blind_M"] = min(r["delta"]["M"] for r in blind["rounds"])
        limits["blind_M"] = tolerance(blind["rounds"][0]["live"]["multi"])
        if not any(gains[k] > limits[k] for k in gains):
            findings.append("no clear improvement")
    if controls is None:
        missing.append("keep / resource checks")
    else:
        findings += controls["problems"]
    status = "INCOMPLETE" if missing else ("FAIL" if findings else "PASS")
    return dict(status=status, problems=findings, missing=missing, gains=gains, tolerances=limits)


def controls(args, adapter):
    import os
    import tempfile
    import gc
    import torch
    import math
    from agents_memory_ledger import keeping
    sys.path.insert(0, str(ROOT / "src/agents_memory_ledger/engine/semantic"))
    errors, results = [], []
    require(args.service_report, "need the service evidence for resource checks")
    service_file, service_hash = Path(args.service_report[0]), args.service_report[1]
    require(file_sha(service_file) == service_hash, "service receipt changed")
    service = load(service_file)
    require(service["candidate_sha256"] == file_sha(adapter / "adapter_model.safetensors") and
            service["mode"] == "service" and service["keep_sha256"] == file_sha(KEEP / "adapter_model.safetensors"),
            "service model mismatch")
    peaks = [r.get("sampled_peak_sidecar_vram_mib") for pair in service["reports"].values() for r in pair]
    require(len(peaks) == 6 and all(x and x > 0 for x in peaks), "no measured sidecar peak")
    if max(peaks) > 4096:
        errors.append("4GiB sidecar VRAM")
    names = ["keeping-holdout.txt", "keeping-holdout-2026-12-07.txt", "keeping-statements.txt"]
    with tempfile.TemporaryDirectory(prefix="scenario-controls-") as tmp:
        os.environ.update(SEMANTIC_DB=str(Path(tmp) / "empty.db"), SEMANTIC_STORE_ID="isolated",
                          SEMANTIC_CACHE=str(Path(tmp) / "cache"), SEMANTIC_DEVICE="cuda",
                          SEMANTIC_JUDGE_MODEL=str(args.base.resolve()), SEMANTIC_KEEP_ADAPTER=str(KEEP))
        import managed_server as side
        for path in (LIVE / "adapter.safetensors", adapter):
            side.JUDGE_ADAPTER = str(path.resolve())
            side.load_judge()
            require(side.STATE.get("judge") and side.STATE["judge"][-1] == "cuda" and
                    side.STATE["keep"], "K-T load failure")
            stats = {}
            for i, name in enumerate(names, 1):
                fixture = HERE / name
                groups = keeping.messages(fixture.read_text("utf-8"))
                n = [23, 24, 20][i-1]
                require(list(map(len, groups)) == [n, n], "K-T fixture inventory")
                samples, durations = [], []
                for label, texts in zip([1, 0], groups, strict=True):
                    for text in texts:
                        pieces = keeping.pieces(text)
                        side.STATE["adapters"].use("judge")
                        start = time.perf_counter()
                        score = max(side.keep_scores(pieces, "keep"), default=0.0)
                        durations.append(1000*(time.perf_counter()-start))
                        require(math.isfinite(score), "non-finite K-T output")
                        samples.append([label, score])
                stats[f"K-T{i}"] = dict(sha256=file_sha(fixture), n=n, samples=samples,
                                       hits=sum(y and p >= .5 for y, p in samples),
                                       fp=sum(not y and p >= .5 for y, p in samples),
                                       p95_ms=sorted(durations)[math.ceil(.95*len(durations))-1])
            results.append(stats)
            side.STATE.update(judge=None, adapters=None, keep=False)
            gc.collect()
            torch.cuda.empty_cache()
        for name, a in results[0].items():
            b = results[1][name]
            if b["hits"] < a["hits"] or b["fp"] > a["fp"] or b["p95_ms"] > 500:
                errors.append(name)
    return dict(problems=errors, results=results, service_sha256=service_hash, peaks_mib=peaks,
                sidecar_sha256=file_sha(Path(side.__file__)), torch=str(torch.__version__))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["history", "service", "blind", "controls", "summary"])
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--embedding", type=Path)
    p.add_argument("--semantic-python", type=Path, default=Path(sys.executable))
    p.add_argument("--blind", type=Path)
    p.add_argument("--blind-sha")
    p.add_argument("--isolation", type=Path)
    p.add_argument("--isolation-sha")
    for k in ("history", "service", "blind", "controls"):
        p.add_argument("--" + k + "-report", nargs=2, metavar=("PATH", "SHA256"))
    args = p.parse_args()
    check_base(args.base)
    adapter, checksum = candidate(args.run)
    common = dict(policy=POLICY, candidate_sha256=checksum, baseline_sha256=LEGACY_SHA,
                  keep_sha256=file_sha(KEEP / "adapter_model.safetensors"),
                  keep_config_sha256=file_sha(KEEP / "adapter_config.json"),
                  lock_sha256=file_sha(LOCK), script_sha256=file_sha(Path(__file__)),
                  evaluation_seed=0, decision_sha256=file_sha(SPEC / "decision.md"))
    if args.mode == "summary":
        loaded, sources = {}, {}
        for k in ("history", "service", "blind", "controls"):
            arg = getattr(args, k + "_report")
            if arg:
                path, expected = Path(arg[0]), arg[1]
                require(file_sha(path) == expected, "changed report")
                record = load(path)
                require(record["mode"] == k and all(record[key] == v for key, v in common.items()),
                        "incompatible reports")
                loaded[k], sources[k] = record, expected
        require("history" in loaded and "service" in loaded, "missing regression results")
        if "controls" in loaded:
            require(loaded["controls"]["service_sha256"] == sources["service"], "resource evidence mismatch")
        if "blind" in loaded:
            require(loaded["blind"]["embedding_sha256"] == loaded["service"]["embedding_sha256"],
                    "different embeddings")
        report = dict(**verdict(**loaded), sources=sources)
    else:
        if args.mode == "history":
            report = historical(args.base, adapter)
        elif args.mode == "controls":
            report = controls(args, adapter)
        else:
            require(args.embedding, "missing BGE-M3 path")
            report = services(args, adapter)
        report["status"] = "FAIL" if report["problems"] else "REGRESSION_OK"
    report.update(mode=args.mode, **common)
    path = args.run / "results" / f"gate-{args.mode}-{POLICY}-{args.run.name}-{time.time_ns()}.json"
    save(path, report)
    print(path, file_sha(path), report["status"], report["problems"])
    return int(report["status"] in {"FAIL", "INCOMPLETE"})


if __name__ == "__main__":
    sys.exit(main())
