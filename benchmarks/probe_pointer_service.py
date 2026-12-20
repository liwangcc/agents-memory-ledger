"""Run the frozen pointer experiment only in isolated benchmark subprocesses."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import probe_pointers as probe
import task_gate as gate

# The service interpreter gets a temporary package with a dedicated entry point.
# The regular engine, sidecar, test driver and data directories are never edited.
ENTRY = """
from pathlib import Path
from . import _probe_cli
from .engine.semantic import judged_recall as rule
from ._probe_policy import supplement

original = rule.decide

def experiment(facts, base, words, ask, tau, cap, addable):
    full, ptr = original(facts, base, words, ask, tau, cap, addable)
    branch, extra = supplement(rule, facts, base, words, ask, addable, full, ptr)
    with Path(__file__).with_name('_calls.txt').open('a', encoding='ascii') as f:
        print(branch if extra else '-', len(extra), file=f)
    return full, ptr + extra

rule.decide = experiment
raise SystemExit(_probe_cli.main())
"""


def isolate(tmp):
    src = probe.ROOT / "src/agents_memory_ledger"
    pkg = Path(tmp) / src.name
    shutil.copytree(src, pkg, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copyfile(probe.policy.__file__, pkg / "_probe_policy.py")
    shutil.copyfile(src / "__main__.py", pkg / "_probe_cli.py")
    (pkg / "__main__.py").write_text(ENTRY, encoding="utf-8")
    return pkg / "_calls.txt"


def compare(name, fixture, previous, current):
    issues = gate.compare(fixture, [previous, current])
    targets = {q["id"]: q["targets"] for q in fixture["queries"]}
    changes = []
    for index, (old, new) in enumerate(zip(previous["rows"], current["rows"], strict=True)):
        if old["shown"] != new["shown"] or old["tail"] != new["tail"]:
            raise ValueError(f"{name} unexpected full change at {old['qid']}")
        prefix = len(old["pointers"])
        if new["pointers"][:prefix] != old["pointers"] or len(new["pointers"]) > probe.rule.POINTERS:
            raise ValueError(f"{name} displaced pointer at {old['qid']}")
        for fid in new["pointers"][prefix:]:
            changes.append(dict(qid=old["qid"], id=fid, repeat=1 + index // len(targets),
                                target=fid in targets[old["qid"]]))
    return dict(issues=issues, added=changes, checked=len(current["rows"]))


def measure(out):
    lock = probe.verify()
    meta = gate.candidate(probe.RUN)
    gate.check_base(probe.BASE)
    prior = probe.read(probe.SERVICE)
    if (prior["candidate_sha256"] != meta["adapter_sha256"] or prior["baseline_sha256"] != gate.LEGACY_SHA):
        raise ValueError("wrong models")
    fixtures = {n: probe.read(probe.HERE / f"{n}.json") for n in ("synthetic-semantic", "synthetic-two-hop")}
    fixtures["tasks"] = gate.task_fixture(probe.read(probe.HERE / "task-recall-dev.json"))
    results = dict(lock=lock, reports={}, against_original={}, cross_model_problems=[])
    with TemporaryDirectory(prefix="ledger-pointer-") as tmp, patch.dict(os.environ, {"PYTHONPATH": tmp}):
        calls = isolate(tmp)
        for name, fixture in fixtures.items():
            digest = gate.sha(json.dumps(fixture, sort_keys=True, ensure_ascii=False).encode())
            reports, checks = [], {}
            for i, adapter in enumerate((gate.OLD / "adapter.safetensors", probe.RUN)):
                arm = ("A", "R")[i]
                old = prior["reports"][name][i]
                if old["fixture_sha256"] != digest or old["repeats"] != 3:
                    raise ValueError("unexpected fixture or repeats")
                opts = SimpleNamespace(fixture=Path(name), repeats=3, semantic_python=Path(sys.executable),
                                       embedding_model=probe.BASE.parent / "bge-m3", reranker_model=probe.BASE,
                                       reranker_adapter=adapter, reminder_adapter=gate.KEEP)
                print("Measuring", name, arm, flush=True)
                calls.write_text("", encoding="ascii")
                report = gate.run.measure(opts, fixture, digest)
                counts = Counter(calls.read_text(encoding="ascii").splitlines())
                if not counts:
                    raise RuntimeError("service did not run the experimental policy")
                check = compare(name, fixture, old, report)
                check["decisions_including_warmup"] = dict(counts)
                checks[arm] = check
                reports.append(report)
                print(name, arm, check, flush=True)
            results["reports"][name] = reports
            results["against_original"][name] = checks
            results["cross_model_problems"].extend(f"{name} {p}" for p in gate.compare(fixture, reports))
    probe.write(out / "service.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=probe.OUT)
    measure(parser.parse_args().out)
