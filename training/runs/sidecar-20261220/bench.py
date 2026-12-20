"""WSL. Offline product checks and end-to-end runs on isolated public stores, no gold in inference."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent / "pipeline-20261219"))
from pipe import ROOT, libraries, load, save
from common import BGE, HS, I2B, OUT as CROSS, rows, sha

OUT = ROOT / "results/sidecar-20261220"
SEM = ROOT / "src/agents_memory_ledger/engine/semantic"
sys.path[:0] = [str(ROOT / "src"), str(SEM)]
ADAPTER = ROOT / "models/instinct-2b/adapter-24l-e2.safetensors"


def ms(start):
    return round((time.perf_counter()-start) * 1000, 4)


def percentiles(data):
    import numpy as np
    return dict(n=len(data), p50=round(float(np.percentile(data, 50)), 4), p95=round(float(np.percentile(data, 95)), 4),
                max=round(max(data), 4))


def rss():
    return int(next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines()
                    if line.startswith("VmRSS:"))) / 1024


def cpu():
    import resource
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import transformers
    import wide_judge
    torch.set_num_threads(4)
    assert not torch.cuda.is_available()
    req = load(HERE.parent / "pipeline-20261219/work/request-d60b20.json")[:31]
    before = rss()
    model = wide_judge.CrossEncoder(HS, "cpu")
    loaded, times = rss(), []
    for r in req:
        docs = [v for _, v in r["docs"]][:46]
        assert len(docs) == 46
        start = time.perf_counter()
        assert len(model(r["text"], docs)) == 46
        times.append(ms(start))
    report = dict(before_mib=before, loaded_mib=loaded, after_mib=rss(), peak_mib=resource.getrusage(0).ru_maxrss/1024,
                  timing=percentiles(times[1:]), pairs=46, threads=4, transformers=transformers.__version__)
    print(report)
    save(OUT / "cpu.json", report)


def load_server(group, work):
    two = group != "hs"
    profile = "instinct-2b-" + group.split("-")[0] if two else "standard"
    hs = group.endswith("hs")
    os.environ.update(SEMANTIC_MODEL=str(BGE), SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "empty"),
                      SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                      SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE=profile, SEMANTIC_JUDGE_MODEL=str(I2B) if two else "",
                      SEMANTIC_JUDGE_ADAPTER=str(ADAPTER) if two else "", SEMANTIC_KEEP_ADAPTER="", SEMANTIC_KEEP_MODEL="",
                      SEMANTIC_WIDE_HS=str(HS) if hs else "")
    import managed_server as server
    import wide_judge
    server.load_model()
    server.load_judge()
    wide_judge.load(server.STATE, os.environ["SEMANTIC_WIDE_HS"], profile, two, server.log_failure)
    assert server.STATE["ready"] and server.STATE["device"] == "cuda"
    assert server.STATE["wide_profile"] == (profile if two else wide_judge.HS)
    assert bool(server.STATE["hs"]) == hs
    assert server.STATE.get("judge_adapter_sha256") == (sha(ADAPTER) if two else None)
    server.release()
    return server


def parity(server, group):
    import torch
    import wide_judge
    pilot = [r for batch in rows("pilot").values() for r in batch]
    state = server.STATE
    report = dict(pairs=sum(len(r["docs"]) for r in pilot))
    if group == "hs":
        ref = load(CROSS / "scores/pilot/hs.json")["scores"]
        expected = {k: v for data in ref.values() for k, v in data.items()}
        diff = []
        for r in pilot:
            actual = state["hs"](r["q"], [v for _, v in r["docs"]])
            diff += [abs(x-y) for x, y in zip(actual, expected[r["qid"]], strict=True)]
        report.update(hs_max=max(diff), reference=sha(CROSS / "scores/pilot/hs.json"))
        print(report)
        assert max(diff) <= 1e-4
        dev = load(ROOT / "benchmarks/results/scenario-v1/b1/jdev.json")
        save(WORK / "hs-language.json", {r["key"]: state["hs"](r["q"], [d["doc"] for d in r["docs"]])
                                         for r in dev if r["docs"]})
    else:
        base = load(WORK / f"{server.PROFILE}-base.json")
        adapted = load(WORK / f"{server.PROFILE}-adapted.json")
        x, y = [], []
        model = state["judge"][1]
        on, off = [], []
        with server.LOCK:
            for _ in range(1000):
                for flag, measured in ((False, off), (True, on)):
                    start = time.perf_counter()
                    wide_judge.switch(model, flag)
                    measured.append(ms(start))
            for r in pilot:
                q, k = r["q"], r["qid"]
                ids, docs = map(list, zip(*r["docs"]))
                read, logits = wide_judge.score(state, q, ids, docs, server.judge_scores)
                assert read == ids and all(p.enabled for p in model.recall_projections)
                x += [abs(a-b) for a, b in zip(base[k], logits, strict=True)]
                values = server.judge_scores(q, docs)["strict"]
                y += [abs(a-b) for a, b in zip(adapted[k], values, strict=True)]
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            wide_judge.switch(model, False)
            after = torch.cuda.memory_allocated()
            wide_judge.switch(model, True)
        report.update(base_max=max(x), adapted_max=max(y), on_ms=percentiles(on), off_ms=percentiles(off),
                      switch_bytes=after-before)
        print(report)
        assert max(x+y) <= 1e-3
    save(OUT / (group + "-parity.json"), report)


def recall(mem, query, session, explicit, lookup):
    trace, original = [], mem.provider.transport

    def observe(route, body, timeout):
        answer = original(route, body, timeout)
        if route in ("/wide", "/judge"):
            trace.append((route, answer))
        return answer

    with patch.object(mem.provider, "transport", observe):
        start = time.perf_counter()
        result = mem.recall(query, agent="benchmark", session_id=session, source="explicit" if explicit else "person")
        took = ms(start)
    if result["degraded"] or not trace or trace[0][0] != ("/wide" if explicit else "/judge"):
        raise RuntimeError((session, result["stages"], result.get("degraded_reason"), [r for r, _ in trace]))
    raw = trace[0][1]
    assert raw["judge_adapter_sha256"] == (None if explicit else sha(ADAPTER))
    scored = [[lookup[r["fact_id"]], r["strict"]] for r in raw["facts"] if "strict" in r]
    return dict(ms=took, pool=raw.get("pool", len(scored)), read=scored, shown=[lookup[k] for k in result["fact_ids"]])


def run_library(server, group, url, work, lib, suite, n, limit):
    from agents_memory_ledger import config, sidecar
    from agents_memory_ledger.core import Memory
    root = work / f"{suite}-{n}"
    root.mkdir()
    settings = config.engine_settings(config.load(root, {}))
    settings.update(semantic_enabled=True, semantic_url=url, semantic_judge=bool(server.JUDGE),
                    semantic_judge_model=server.JUDGE, semantic_timeout_ms=5000, semantic_wide=True,
                    semantic_wide_hs=group.endswith("hs"))
    with closing(Memory(root, settings, mapped_facts=False)) as mem:
        server.DB = Path(mem.provider.store.db_path).resolve()
        server.STORE_ID = sidecar.store_id(server.DB)
        server.CACHE = root / "index"
        server.CACHE.mkdir()
        server.STATE.update(vecs={}, hashes={})
        ids = {}
        for key, body in lib["facts"].items():
            reply = mem.call("fact_store", dict(action="add", title=key.split("|", 1)[-1], content=body,
                                                keywords=[], origin="said"))
            assert reply.get("status") == "added", (key, reply.get("status"))
            ids[reply["fact_id"]] = key
        records, _, pending = server.sync()
        assert not pending and len(records) == len(ids)
        health = sidecar.health(url)
        assert health["ok"] and health["wide_profile"] and health["facts_indexed"] == len(ids)
        for i, q in enumerate(lib["queries"][:3 if not n or suite == "locomo" else 0]):
            recall(mem, q["q"], f"warm-{i}", True, ids)
        data, push, wide = {}, [], []
        if not n and server.JUDGE and suite == "locomo" and not (OUT / (group + "-alternating.json")).exists():
            for i, q in enumerate(lib["queries"][:33]):
                a = recall(mem, q["q"], f"push-{i}", False, ids)
                b = recall(mem, q["q"], f"asked-{i}", True, ids)
                if i >= 3:
                    push.append(a["ms"])
                    wide.append(b["ms"])
            result = dict(push=percentiles(push), wide=percentiles(wide))
            print("alternating", group, result)
            save(OUT / (group + "-alternating.json"), result)
        partial = WORK / group / f"{suite}-{n}.jsonl"
        partial.parent.mkdir(parents=True, exist_ok=True)
        if partial.exists() and not limit:
            data = dict(json.loads(line) for line in partial.read_bytes().splitlines())
        with partial.open("a", encoding="utf-8") as stream:
            for i, q in enumerate(lib["queries"][:limit], 1):
                if q["key"] in data:
                    continue
                data[q["key"]] = recall(mem, q["q"], q["key"], True, ids)
                if not limit:
                    stream.write(json.dumps([q["key"], data[q["key"]]]) + "\n")
                    stream.flush()
                if i % 50 == 0:
                    print(group, suite, n, i, len(lib["queries"]), percentiles([r["ms"] for r in data.values()]))
        return data


def run(args):
    group = args.group
    print("WSL measurement", group, "pid", os.getpid())
    if group == "cpu":
        return cpu()
    import torch
    assert torch.cuda.get_device_name() == "NVIDIA GeForce RTX 4060 Laptop GPU"
    torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory(prefix="ledger-wide-") as tmp:
        work = Path(tmp)
        server = load_server(group, work)
        if args.parity:
            parity(server, group)
        if args.measure:
            import wide_judge
            for r in load(HERE.parent / "pipeline-20261219/work/request-d60b20.json")[:40]:
                ids, docs = map(list, zip(*r["docs"]))
                with server.LOCK:
                    wide_judge.score(server.STATE, r["text"], ids, docs, server.judge_scores)
            torch.cuda.synchronize()
            report = dict(allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                          reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                          smi=subprocess.check_output(["/usr/lib/wsl/lib/nvidia-smi",
                              "--query-compute-apps=pid,process_name,used_memory", "--format=csv"], text=True).strip())
            print("GPU", group, report)
            save(OUT / (group + "-memory.json"), report)
        if not args.suites:
            return
        libs = libraries()
        with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
            url = f"http://127.0.0.1:{http.server_port}"
            threading.Thread(target=http.serve_forever, daemon=True).start()
            try:
                for suite in args.suites:
                    for n, lib in enumerate(libs[suite]):
                        path = WORK / group / f"{suite}-{n}.json"
                        if path.is_file() and not args.limit:
                            continue
                        data = run_library(server, group, url, work, lib, suite, n, args.limit)
                        print("completed", group, suite, n, len(data), torch.cuda.max_memory_allocated()/2**20)
                        if args.limit:
                            return
                        save(path, data)
            finally:
                http.shutdown()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=["cpu", "hs", "bf16", "int8", "bf16-hs", "int8-hs"])
    cli.add_argument("--parity", action="store_true")
    cli.add_argument("--measure", action="store_true")
    cli.add_argument("--suites", nargs="+", choices=["locomo", "lme"])
    cli.add_argument("--limit", type=int)
    run(cli.parse_args())
