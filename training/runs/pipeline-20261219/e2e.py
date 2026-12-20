"""End to end through the product: an isolated store per LoCoMo conversation, the real core and engine, and the
sidecar's own module serving in this process (WSL, CUDA). No daily service, no gold.

Each question is recalled twice in sessions of its own, as a recall the model asked for: once with wide recall off
(the usual judged layout) and once with it on. Every reading the judge gave is kept, so other display rules can be
replayed offline on the pool the product really built."""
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

from pipe import OUT, ROOT, libraries
from common import BGE, HS, I2B, Q06, Q06_LORA  # noqa: E402 - rerank-cross

sys.path[:0] = [str(ROOT / "src")]
SEMANTIC = ROOT / "src/agents_memory_ledger/engine/semantic"
JUDGES = {"i2b-base": ("instinct-2b-bf16", I2B, ""),  # no adapter: loaded as rerank-cross loaded it
          "q06-lora": ("standard", Q06, str(Q06_LORA)),  # the 2026-12-18 third-epoch adapter
          "q06-daily": ("standard", Q06, str(ROOT / "models/recall-lora/adapter.safetensors")),
          # the small cross-encoder as the only judge: the sidecar cannot load one, so its reading is put in the
          # sidecar's place here, and the gap table gets the row study.py calibrate measured for it
          "hs": ("hs-rerank-1", "", "")}
HS_RULE = (6.0, None)


def serve(group, work):
    profile, base, adapter = JUDGES[group]
    os.environ.update(SEMANTIC_MODEL=str(BGE), SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "empty"),
                      SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                      SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE=profile, SEMANTIC_JUDGE_MODEL=str(base),
                      SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_KEEP_ADAPTER="", SEMANTIC_KEEP_MODEL="")
    sys.path.insert(0, str(SEMANTIC))
    import managed_server as server
    if group == "hs":
        import torch
        from sentence_transformers import CrossEncoder
        model = CrossEncoder(str(HS), device="cuda", activation_fn=torch.nn.Identity())
        server.STATE.update(judge=model, window=None, judge_adapter_sha256=None)
        server.PROFILE = profile
        server.judge_scores = lambda q, docs, reading="strict": {reading: model.predict(
            [(q, d) for d in docs], batch_size=16, show_progress_bar=False).tolist()}
    elif group == "i2b-base":
        import instinct
        model, tok = instinct._load(base)
        server.STATE["judge"] = instinct._compact(model, tok, [2083, 9405])
        server.STATE["window"] = instinct.BATCH[profile]
        server.STATE["judge_adapter_sha256"] = None
    else:
        server.load_judge()
    assert server.STATE["judge"] is not None
    server.load_model()
    assert server.STATE["ready"] and server.STATE["device"] == "cuda"
    return server


def recall(mem, query, session, wide):
    provider, trace, original = mem.provider, [], mem.provider.transport

    def observe(route, request, timeout):
        response = original(route, request, timeout)
        if route == "/judge":
            trace.append(dict(asked=len(request["ids"]), k=request["k"], scores_only=bool(request.get("scores_only")),
                              rows=[[f["fact_id"], f.get("strict"), f.get("rank")] for f in response["facts"]]))
        return response

    provider._wide = wide
    start = time.perf_counter()
    with patch.object(provider, "transport", observe):
        result = mem.recall(query, agent="benchmark", session_id=session, source="explicit")
    ms = (time.perf_counter() - start) * 1000
    assert not result["degraded"], (result.get("stages"), result.get("degraded_reason"))
    shown = result["fact_ids"]
    names = [bool(provider._retriever.names_fit(query, dict(r))) for i in shown for r in provider.store.read(
        "SELECT fact_id, content, tags FROM facts WHERE fact_id = ?", (i,))]
    return dict(shown=shown, pointers=[int(i) for i in re.findall(r"(?m)^#(\d+)=", result["block"])],
                names_fit=names, ms=round(ms, 1), judge=trace, stage=result["stages"]["judge"])


def main(group, only, suite="locomo"):
    import torch
    from agents_memory_ledger import config, sidecar
    from agents_memory_ledger.core import Memory
    from agents_memory_ledger.engine.semantic import wide_recall

    arms = (("usual", False), ("wide", True))
    if group == "hs":  # the usual layout's formula was fitted to another judge's logits: only the wide one is read
        wide_recall.RULES[JUDGES[group][0], None] = HS_RULE
        arms = arms[1:]

    dest = OUT / "e2e" / group
    dest.mkdir(parents=True, exist_ok=True)
    libs = libraries()[suite]
    with tempfile.TemporaryDirectory(prefix="ledger-pipeline-") as tmp:
        work = Path(tmp)
        server = serve(group, work)
        with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
            url = f"http://127.0.0.1:{http.server_port}"
            threading.Thread(target=http.serve_forever, daemon=True).start()
            try:
                for n, lib in enumerate(libs):
                    path = dest / f"{suite}-{n}.json"
                    if path.exists() or (only is not None and n != only):
                        continue
                    root = work / str(n)
                    root.mkdir()
                    settings = config.engine_settings(config.load(root, {}))
                    settings.update(semantic_enabled=True, semantic_url=url, semantic_judge=True,
                                    semantic_judge_model=server.JUDGE, semantic_timeout_ms=5000, semantic_wide=True)
                    with closing(Memory(root, settings, mapped_facts=False)) as mem:
                        server.DB = Path(mem.provider.store.db_path).resolve()
                        server.STORE_ID = sidecar.store_id(server.DB)
                        server.CACHE = root / "index"
                        server.CACHE.mkdir()
                        server.STATE.update(vecs={}, hashes={})
                        ids, start = {}, time.perf_counter()
                        for key, body in lib["facts"].items():
                            reply = mem.call("fact_store", dict(action="add", title=key.split("|", 1)[-1], content=body,
                                                                keywords=[], origin="said"))
                            assert reply.get("status") == "added", (key, reply)
                            ids[reply["fact_id"]] = key
                        records, _, pending = server.sync()
                        assert not pending and len(records) == len(ids)
                        write_s = time.perf_counter() - start
                        health = sidecar.health(url)
                        assert health["ok"] and health["judge"] and health["facts_indexed"] == len(ids), health
                        torch.cuda.reset_peak_memory_stats()
                        for q in lib["queries"][:3 if n == 0 or suite == "locomo" else 0]:  # warm both layouts
                            for arm, wide in arms:
                                recall(mem, q["q"], f"warm-{arm}-{q['key']}", wide)
                        rows = {}
                        for i, q in enumerate(lib["queries"], 1):
                            row = {}
                            for arm, wide in arms:
                                got = recall(mem, q["q"], f"{arm}-{q['key']}", wide)
                                for name in ("shown", "pointers"):
                                    got[name] = [ids[x] for x in got[name]]
                                for call in got["judge"]:
                                    call["rows"] = [[ids[f], s, r] for f, s, r in call["rows"]]
                                row[arm] = got
                            rows[q["key"]] = row
                            if i % 50 == 0:
                                print(group, n, i, "/", len(lib["queries"]), flush=True)
                        path.write_text(json.dumps(dict(
                            group=group, library=n, facts=len(ids), write_seconds=round(write_s, 1), rows=rows,
                            judge_profile=health.get("judge_profile"),
                            judge_adapter_sha256=health.get("judge_adapter_sha256"),
                            peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20))), encoding="utf-8")
                        print("completed", group, n, len(rows), f"write {write_s:.0f}s", flush=True)
            finally:
                http.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=sorted(JUDGES))
    parser.add_argument("--only", type=int)
    parser.add_argument("--suite", choices=["locomo", "lme"], default="locomo")
    args = parser.parse_args()
    main(args.group, args.only, args.suite)
