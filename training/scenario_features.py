"""Record label-free first-hop inputs from an ephemeral synthetic S service."""
from __future__ import annotations

import argparse
from contextvars import ContextVar
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import scenario_data as sd
from scenario_isolate import BGE, model_files
from scenario_keywords import ROOT, SOURCE, require, save, load
from scenario_select import BASE, LIVE
from task_recall import lines, sha
from v4_data import LEGACY_SHA, check_base, file_sha

KEEP = ROOT / "models/keep-lora"
sys.path.insert(0, str(SOURCE.parent))


def traced_service():
    """Only entered by the dedicated benchmark subprocess, never installed in the app."""
    from agents_memory_ledger.engine.semantic import SemanticHolographicProvider as Provider, judged_recall
    import runpy
    trace = Path(sys.argv[2]).resolve()
    require(sys.argv[3:6] == ["service", "run", "--data-dir"] and
            Path(sys.argv[6]).resolve() == trace.parent and trace.parent.name.startswith("ledger-sdev-")
            and trace.parent.parent == Path(tempfile.gettempdir()).resolve() and not trace.exists(),
            "trace requires new private temporary directory")
    sys.argv = ["agents_memory_ledger", *sys.argv[3:]]
    original, block = judged_recall.decide, Provider._judge_block
    query = ContextVar("question")

    def observe(self, q, *args):
        token = query.set(q)
        try:
            return block(self, q, *args)
        finally:
            query.reset(token)

    def record(facts, base, words, ask, tau, cap, addable, *args, **kwargs):
        result = original(facts, base, words, ask, tau, cap, addable, *args, **kwargs)
        docs = [dict(key=f["fact_id"], rank=f["rank"], cos=f["cos"], words=f["fact_id"] in words,
                     addable=bool(addable(f["fact_id"])), strict=f["strict"]) for f in facts]
        row = dict(q=query.get(), base=base, ask=ask, tau=tau, cap=cap, docs=docs, decision=result,
                   judge_profile=kwargs.get("judge_profile", args[0] if args else None),
                   judge_adapter_sha256=kwargs.get("judge_adapter_sha256"))
        with trace.open("ab") as out:
            out.write(lines([row]))
        return result

    with patch.object(Provider, "_judge_block", observe), patch.object(judged_recall, "decide", record):
        runpy.run_module("agents_memory_ledger", run_name="__main__")


def inputs(scene):
    return dict(facts=[dict(id=f["fact_id"], content=f["content"], title=f["title"], keywords=f["keywords"])
                       for f in scene["facts"]],
                queries=[dict(id=q["query_id"], text=q["text"]) for q in scene["queries"]], source="person")


def capture(fixture, python, embedding, base):
    import run
    ids = {}
    with tempfile.TemporaryDirectory(prefix="ledger-sdev-") as folder:
        data = Path(folder).resolve()
        trace = data / "trace.jsonl"
        spawn, call = subprocess.Popen, run.client.call

        def launch(argv, **kwargs):
            if argv[:3] == [sys.executable, "-m", "agents_memory_ledger"]:
                require(argv[3:] == ["service", "run", "--data-dir", str(data)], "unexpected service")
                argv = [sys.executable, "-B", str(Path(__file__).resolve()), "_service", str(trace), *argv[3:]]
            return spawn(argv, **kwargs)

        def logged(service, verb, route, *args, **kw):
            code, res = call(service, verb, route, *args, **kw)
            if route == "/v1/tools/call" and code == 200:
                entry = fixture["facts"][len(ids)]
                require(args[0]["args"]["content"] == entry["content"], "unexpected add order")
                ids[res["result"]["fact_id"]] = entry["id"]
            return code, res

        with patch.object(run.subprocess, "Popen", launch), patch.object(run.client, "call", logged):
            r = run.run(data, fixture, 1, semantic_python=python, embedding_model=embedding,
                        reranker_model=base, reranker_adapter=LIVE / "adapter.safetensors", reminder_adapter=KEEP)
        info = r["semantic"]
        require(info["device"].startswith("cuda") and info["judge_loaded"] and info["reminder_loaded"]
                and len(ids) == len(fixture["facts"]), "missing GPU or models")
        raw = [json.loads(x) for x in trace.read_bytes().splitlines()]
        n = len(fixture["queries"])
        require(len(raw) == 2*n and raw[:n] == raw[n:], "missing or unstable first hop")
        return ids, raw[n:], info


def normalize(scene, ids, trace):
    docs = sd.documents(scene)
    require(len(ids) == len(docs) and set(ids.values()) == set(docs), "missing fact")
    results = []
    for q, event in zip(scene["queries"], trace, strict=True):
        require(q["text"] == event["q"] and event["tau"] == .55 and event["cap"] == 7
                and event["ask"] and set(event["base"]) <= ids.keys(), "unexpected decision input")
        facts = event["docs"]
        require(sorted(x["rank"] for x in facts) == list(range(len(ids)))
                and {x["key"] for x in facts} == ids.keys()
                and all(math.isfinite(x["cos"]) and math.isfinite(x["strict"]) for x in facts),
                "missing S candidate or reading")
        converted = [dict(key=ids[x["key"]], doc=docs[ids[x["key"]]], rank=x["rank"], cos=x["cos"],
                          words=x["words"], addable=x["addable"]) for x in facts]
        results.append(dict(key=scene["scenario_id"] + "/" + q["query_id"], q=q["text"], ask=event["ask"],
                            base=[ids[i] for i in event["base"]], docs=converted))
    return results


def build(folder, digest, python, embedding, base, out):
    from scenario_seal import expand
    from scenario_b2 import s_metrics
    check_base(base)
    require(file_sha(LIVE / "adapter.safetensors") == LEGACY_SHA, "LIVE drift")
    dev = list(expand(folder, digest, "dev"))
    expected = {k.removeprefix("scenario-v1/"): (q, doc, y) for k, q, doc, y in dev}
    ids = {k.split("/")[0] for k in expected}
    require(len(ids) == 20, "wrong development set")
    meta = load(folder / "manifest.json")
    scenes = [s for s in sd.read_lines(folder / "rows.jsonl", meta["files"]["rows.jsonl"])
              if s["scenario_id"] in ids]
    features, reference, decisions, details = [], {}, {}, {}
    for scene in scenes:
        fixture = inputs(scene)
        mapping, trace, info = capture(fixture, python, embedding, base)
        part = normalize(scene, mapping, trace)
        details[scene["scenario_id"]] = dict(input_sha256=sha(lines([fixture])), trace_sha256=sha(lines(trace)),
                                             semantic=info)
        for row, event in zip(part, trace, strict=True):
            key = row["key"]
            reference[key] = {mapping[d["key"]]: d["strict"] for d in event["docs"]}
            full, pointers = [[mapping[i] for i in seq] for seq in event["decision"]]
            decisions[key] = dict(full=full, pointers=pointers)
            row["targets"] = []
            for d in row["docs"]:
                q, doc, y = expected.pop(key + "/" + d["key"])
                require((q, doc) == (row["q"], d["doc"]), "different S prompt")
                if y:
                    row["targets"].append(d["key"])
        features.extend(part)
        print(len(details), "/20 captured", flush=True)
    require(not expected and s_metrics(features, reference)[1] == decisions, "one-hop replay mismatch")
    save(out, dict(seal=digest, features=features, sources=details, service_live=reference, one_hop=decisions,
                   script_sha256=file_sha(Path(__file__)), run_sha256=file_sha(ROOT / "benchmarks/run.py"),
                   embedding=model_files(embedding), live=LEGACY_SHA, evaluation_seed=0,
                   keep=file_sha(KEEP / "adapter_model.safetensors")))
    print(file_sha(out))


if __name__ == "__main__":
    if sys.argv[1:2] == ["_service"]:
        traced_service()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--seal", type=Path, required=True)
        parser.add_argument("--sha256", required=True)
        parser.add_argument("--semantic-python", type=Path, required=True)
        parser.add_argument("--embedding", type=Path, default=BGE)
        parser.add_argument("--base", type=Path, default=BASE)
        parser.add_argument("--out", type=Path, required=True)
        a = parser.parse_args()
        build(a.seal, a.sha256, a.semantic_python, a.embedding, a.base, a.out)
