"""Per-question gates for a frozen recall candidate. Never writes to the user's store."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
import run
from task_recall import FIELDS, RACE, REVIEWED, external, grams, norm, sealed, sha
from v4_data import LEGACY_SHA, check_base, file_sha

OLD = ROOT / "models/recall-lora"
KEEP = ROOT / "models/keep-lora"


def candidate(folder):
    meta = json.loads((folder / "manifest.json").read_bytes())
    if (meta["status"] != "complete" or meta["task"] != "judge" or "task_v2" not in meta["data"]
            or file_sha(folder / "adapter_model.safetensors") != meta["adapter_sha256"]):
        raise ValueError("expected a frozen task-v2 adapter")
    if file_sha(OLD / "adapter.safetensors") != LEGACY_SHA:
        raise ValueError("baseline changed")
    checks = sorted((folder / "results").glob("dev-consistency-*.json"), key=lambda p: p.stat().st_mtime_ns)
    check = json.loads(checks[-1].read_bytes()) if checks else {}
    if not check.get("passed") or check["n"] != 100 or not 0 <= check["max_absolute_difference"] <= .001:
        raise ValueError("missing or failed dev verification")
    return meta


def history_problems(rows, before, after):
    if not rows or len(rows) != len(before) or set(before) != set(after) or set(before) != {r["key"] for r in rows}:
        raise ValueError("history receipt mismatch")
    issues = []
    for row in rows:
        key = row["key"]
        old, new = before[key], after[key]
        wanted, allowed = set(row["targets"]), set(row["ok"])
        for result in (old, new):
            ids = result["full"] + result["pointers"]
            if len(set(ids)) != len(ids) or not set(ids) <= {d["key"] for d in row["docs"]}:
                raise ValueError(f"{key}: invalid historical output")
        lost = [x for n, x in enumerate(old["full"]) if x in wanted and x not in new["full"][:n + 1]]
        lost += sorted((set(old["pointers"]) & wanted) - set(new["full"]) - set(new["pointers"]))
        noise = set(new["full"]) - set(old["full"]) - wanted - allowed
        extra = set(new["pointers"]) - set(old["full"]) - set(old["pointers"]) - wanted - allowed
        if lost or noise or extra:
            issues.append(dict(id=key, lost=lost, noise=sorted(noise), extra_pointers=sorted(extra)))
    return issues


def historical(args):
    import judge

    rows, _ = judge.cases(args.recall_race)
    records, scores = [], []
    for folder in (OLD, args.candidate):
        details = {}
        scores.append(judge.evaluate(args.base, folder, rows, details=details, unmerged=True))
        records.append(details)
    held = [r for r in rows if r["group"] != "dev"]
    if (len(held), sum(r["group"] == "test" for r in held)) != (396, 360):
        raise ValueError("missing historical queries")
    issues = history_problems(held, *[{r["key"]: d[r["key"]] for r in held} for d in records])
    return dict(scores=scores, problems=issues, compared=len(held), records=records)


def task_fixture(cases):
    facts, queries = [], []
    for case in cases:
        key = case["id"]
        facts.append(dict(id=key, content=case["fact"], keywords=[case["fact"].split()[0][:40]]))
        for label in ("applies", "out_of_scope"):
            queries.append(dict(id=f"{key}-{label}", text=case[label],
                                targets=[key] if label == "applies" else []))
    return dict(facts=facts, queries=queries, source="person")


def blind_fixture(args, meta):
    raw = args.blind.read_bytes()
    if not args.blind_sha or sha(raw) != args.blind_sha:
        raise ValueError("blind file differs from preregistered digest")
    rows, audit = sealed(args.sealed)
    if audit["dataset_sha256"] != meta["data"]["files"][-1]["sha256"]:
        raise ValueError("different training data")
    known = {norm(s) for s in external(args.recall_race)}
    known.update(norm(r[f]) for r in rows for f in FIELDS)
    cases = json.loads(raw)
    if len(cases) < 50 or len(set(c["id"] for c in cases)) != len(cases):
        raise ValueError("expected at least 50 independent contrast pairs")
    old = [grams(s) for s in known]
    seen = set()
    for case in cases:
        for field in ("fact", "applies", "out_of_scope"):
            s = norm(case[field])
            g = grams(s)
            if (not s or s in known or s in seen or
                    any(len(h & g) >= .6 * len(h | g) for h in old)):
                raise ValueError(f"overlap at {case['id']}/{field}")
            seen.add(s)
    return task_fixture(cases)


def compare(fixture, reports, blind=False):
    for report in reports:
        sem = report["semantic"]
        if not (sem["device"].startswith("cuda") and sem["judge_loaded"] and sem["reminder_loaded"]):
            raise ValueError("missing CUDA, judge or keep adapter")
        if report["summary"] != run.summarize(report["rows"], fixture, report["repeats"]):
            raise ValueError("receipt summary mismatch")
        if any("tail" not in r or "pointers" not in r for r in report["rows"]):
            raise ValueError("missing receipt detail")
    issues = run.regressions(*reports, fixture)
    if blind:
        # Count distinct full hits and clean negatives separately for each repetition.
        width = len(fixture["queries"])
        for offset in range(0, len(reports[0]["rows"]), width):
            a, b = [run.summarize(r["rows"][offset:offset + width], fixture, 1) for r in reports]
            if not (b["hits_at_5"] > a["hits_at_5"]
                    or b["negative_queries_with_output"] < a["negative_queries_with_output"]):
                issues.append(f"no blind improvement in round {offset // width + 1}")
    return issues


def services(args, meta):
    fixtures = {}
    if args.mode == "blind":
        fixtures["blind"] = blind_fixture(args, meta)
    else:
        for name in ("synthetic-semantic", "synthetic-two-hop"):
            fixtures[name] = json.loads((HERE / f"{name}.json").read_bytes())
        fixtures["tasks"] = task_fixture(json.loads((HERE / "task-recall-dev.json").read_bytes()))
    result = dict(problems=[], reports={})
    for name, fixture in fixtures.items():
        digest = sha(json.dumps(fixture, sort_keys=True, ensure_ascii=False).encode())
        reports = []
        for adapter in (OLD / "adapter.safetensors", args.candidate):
            opts = SimpleNamespace(fixture=Path(name), repeats=args.repeats, semantic_python=args.semantic_python,
                                   embedding_model=args.embedding, reranker_model=args.base,
                                   reranker_adapter=adapter, reminder_adapter=KEEP)
            reports.append(run.measure(opts, fixture, digest))
        result["reports"][name] = reports
        result["problems"].extend(f"{name} {p}" for p in compare(fixture, reports, args.mode == "blind"))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("history", "service", "blind"))
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--recall-race", type=Path, default=RACE)
    p.add_argument("--embedding", type=Path)
    p.add_argument("--semantic-python", type=Path, default=Path(sys.executable))
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--blind", type=Path)
    p.add_argument("--blind-sha")
    p.add_argument("--sealed", type=Path, default=REVIEWED)
    args = p.parse_args()
    if args.mode != "history" and (not args.embedding or args.repeats < 1):
        p.error("service and blind require --embedding and one or more repeats")
    if args.mode == "blind" and not (args.blind and args.blind_sha):
        p.error("blind requires --blind and --blind-sha")
    check_base(args.base)
    meta = candidate(args.candidate)
    report = historical(args) if args.mode == "history" else services(args, meta)
    report.update(mode=args.mode, baseline_sha256=LEGACY_SHA, candidate_sha256=meta["adapter_sha256"],
                  blind_sha256=args.blind_sha, passed=not report["problems"])
    path = args.candidate / "results" / f"gate-{args.mode}-{time.time_ns()}.json"
    with path.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(path, "PASS" if report["passed"] else "FAIL", len(report["problems"]), "regressions")
    return int(not report["passed"])


if __name__ == "__main__":
    sys.exit(main())
