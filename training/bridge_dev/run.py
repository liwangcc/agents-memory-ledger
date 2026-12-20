"""Isolated CUDA pilot. No production connections or public/acceptance fixture loading."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from unittest.mock import patch

from cases import SCENES, build, metadata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "training/runs/analysis-20261219"), str(ROOT / "training"), str(ROOT / "src")]
import challenge as ch
from agents_memory_ledger import config, sidecar
from agents_memory_ledger.core import Memory
from agents_memory_ledger.engine.semantic import safe_to_show, secret_in
from scenario_isolate import BGE

CAP = 128
ARMS = {"A": (False, False, 5), "B": (True, False, 5), "C": (False, True, 5),
        "D": (True, True, 5), "V": (False, False, 10)}


def write_json(path, data):
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)


def query_one(mem, server, facts, ids, bm25, sizes, params, use_bridge, query, session):
    start = time.perf_counter()
    provider = mem.provider
    trace = {}
    original = provider.transport

    def observe(route, request, timeout):
        response = original(route, request, timeout)
        if route == "/judge":
            stage = "second" if request.get("scores_only") else "first"
            assert stage not in trace
            trace[stage] = [f["fact_id"] for f in response["facts"] if "strict" in f]
            if stage == "first":
                trace["base"] = request["ids"]
        return response

    with patch.object(provider, "transport", observe):
        result = mem.recall(query, agent="benchmark", session_id=session, source="explicit")
    assert not result["degraded"] and "first" in trace, result.get("stages")
    shown = result["fact_ids"][:5]
    ptr = [int(i) for i in re.findall(r"(?m)^#(\d+)=", result["block"])]
    ask = provider._asks(query) and not secret_in(query)

    def allowed(i):
        f = facts[i]
        return (f["trust_score"] >= provider._sem_min_trust and provider._recallable(f)
                and safe_to_show(f["content"]) and not secret_in(f["content"])
                and (i in trace["base"] or provider._retriever.names_fit(query, f)))

    sparse = bm25(query, 5)
    lexical = [(r["fact_id"], r["strict"]) for r in server.score_ids(query, sparse, provider._sem_min_trust)]
    assert [i for i, _ in lexical] == sparse
    pool = set(trace["first"] + sparse + ptr)
    eligible = {i for i in pool if allowed(i)}
    context_ids, additions = [], []
    if use_bridge and ask and 0 < len(shown) < 5:
        seeds = [facts[i] for i in shown if allowed(i)][:2]
        ctx = ch.POLICY.rule.two_hop_query(query, seeds)
        if seeds and not secret_in(ctx):
            nearby, _, _ = server.sync_and_candidates(ctx, -1.0, 20, provider._sem_min_trust)
            # Preserve native results and allow contextual rejudging of hidden first-pass items.
            excluded = set(shown + trace.get("second", []))
            context_ids = [r["fact_id"] for r in nearby
                           if r["fact_id"] not in excluded and allowed(r["fact_id"])][:8]
            scores = server.score_ids(ctx, context_ids, provider._sem_min_trust)
            additions = ch.POLICY.rule.two_hop_pick(scores, limit=5-len(shown), addable=allowed)
    chosen, _ = ch.supplement(shown + additions, ptr, trace["first"], lexical, eligible, ask, **params)
    total, final = 0, []
    for i in chosen:
        if total + sizes[i] > CAP:
            break
        total += sizes[i]
        final.append(i)
    elapsed = (time.perf_counter()-start)*1000
    stages = dict(native=shown, first=trace["first"], second=trace.get("second", []),
                  lexical=sparse, eligible=sorted(eligible), semantic=context_ids, added=additions, final=final)
    return dict(ms=round(elapsed, 2), tokens=total, truncated=len(chosen)>len(final),
                **{k: [ids[i] for i in values] for k, values in stages.items()})


def measure(root, server, url, model, texts, queries, arm, params):
    aliases, bridge, depth = ARMS[arm]
    settings = config.engine_settings(config.load(root, {}))
    settings.update(semantic_enabled=True, semantic_url=url, semantic_judge=True,
                    semantic_judge_model=server.JUDGE, semantic_two_hop=True, semantic_timeout_ms=5000)
    with closing(Memory(root, settings, mapped_facts=False)) as mem, patch.dict(server.JUDGE_NEAREST, cuda=depth):
        server.DB = Path(mem.provider.store.db_path).resolve()
        assert root.resolve() in server.DB.parents
        server.STORE_ID = sidecar.store_id(server.DB)
        server.CACHE = root / "index"
        server.CACHE.mkdir()
        server.STATE.update(vecs={}, hashes={})
        ids = {}
        start = time.perf_counter()
        tags = metadata(texts) if aliases else {}
        for k, body in texts.items():
            reply = mem.call("fact_store", dict(action="add", title=k, content=body,
                                                keywords=tags.get(k, []), origin="said"))
            assert reply.get("status") == "added", (k, reply)
            ids[reply["fact_id"]] = k
        records, _, pending = server.sync()
        assert not pending and len(records) == len(ids) == len(texts)
        facts = {r["fact_id"]: dict(r) for r in records}
        assert all(f["content"] == texts[ids[i]] for i, f in facts.items())
        assert all(all(t in facts[i]["tags"] for t in tags.get(k, [])) for i, k in ids.items())
        bm25 = ch.fx.index({i: texts[k] for i, k in ids.items()})
        write_ms = round((time.perf_counter()-start)*1000, 2)
        health = sidecar.health(url)
        assert health["ok"] and health["judge_profile"] == ch.PROFILE
        assert health["judge_adapter_sha256"] == model["sha256"] and health["facts_indexed"] == len(ids)
        tok = server.STATE["judge"][0]
        sizes = {i: len(tok.encode(texts[k], add_special_tokens=False)) for i, k in ids.items()}
        rows = [query_one(mem, server, facts, ids, bm25, sizes, params, bridge, query, f"trial-{n}")
                for n, query in enumerate(queries)]
        return dict(rows=rows, write_ms=write_ms, sizes={ids[i]: n for i, n in sizes.items()})


def main():
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    assert ch.file_sha(ch.sc.LOCK) == ch.PARENT
    lock = ch.load(ch.LOCK)
    assert ch.file_sha(ch.LOCK) == ch.load(ch.DEST/"summary.json")["frozen_sha256"]
    model = ch.load(ch.sc.LOCK)["models"][ch.PROFILE]["model"]
    assert lock["adapter"] == model["sha256"]
    assert all(ch.file_sha(ROOT / name) == digest for name, digest in lock["sources"].items())
    stores = [build(s) for s in SCENES]
    write_json(dest/"plan.json", dict(arms=ARMS, cap=CAP, params=lock["params"], adapter=lock["adapter"],
               stores=ch.sc.fingerprint(stores), scripts={p.name: ch.file_sha(p) for p in (HERE/"cases.py", HERE/"run.py")}))
    with tempfile.TemporaryDirectory(prefix="ledger-bridge-") as work:
        root = Path(work)
        os.environ.update(SEMANTIC_MODEL=str(BGE), SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(root/"empty"))
        ch.sc.scorer(ch.PROFILE, model)
        import managed_server as server
        server.load_model()
        assert server.STATE["ready"] and server.STATE["device"] == "cuda"
        with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
            url = f"http://127.0.0.1:{http.server_port}"
            worker = threading.Thread(target=http.serve_forever, daemon=True)
            worker.start()
            try:
                for n, (texts, rows) in enumerate(stores):
                    order = list(ARMS)
                    for arm in order[n:] + order[:n]:
                        path = root/f"{n}-{arm}"
                        path.mkdir()
                        torch.cuda.reset_peak_memory_stats()
                        result = measure(path, server, url, model, texts, [r["q"] for r in rows], arm, lock["params"])
                        result["peak_mib"] = round(torch.cuda.max_memory_allocated()/2**20)
                        write_json(dest/f"{n}-{arm}.json", result)
                        print("completed", n, arm, len(rows), result["peak_mib"], flush=True)
            finally:
                http.shutdown()
                worker.join()


if __name__ == "__main__":
    main()
