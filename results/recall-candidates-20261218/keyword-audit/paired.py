"""Isolated retrieval audit for the repository's four fictional fixtures. Run from the repo root."""
import argparse
from contextlib import closing
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "src")]
from agents_memory_ledger import config, sidecar
from agents_memory_ledger.core import Memory
import evaluate_20261218 as ev
import score_20261218 as scoring
from scenario_isolate import BGE
from fixtures_20261218 import bundled

HERE = Path(__file__).resolve().parent
LOCK_DIGEST = "0c368aec8a252e527c92e63e6a90c70eab5ab7f198459a093b5b300cbc25af55"


def source(suite):
    pack = ev.load(ROOT / "benchmarks" / (suite + ".json"))
    if suite == "real-tasks":
        return source("synthetic-semantic") + pack["extra_facts"]
    return pack["facts"]


def run_one(server, profile, info, suite, rows, arm, temp):
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
        settings = config.engine_settings(config.load(temp, {}))
        settings.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}",
                        semantic_judge=True, semantic_judge_model=server.JUDGE,
                        semantic_two_hop=arm != "one_hop", semantic_timeout_ms=3000)
        with closing(Memory(temp, settings, mapped_facts=False)) as mem:
            server.DB = Path(mem.provider.store.db_path).resolve()
            assert temp.resolve() in server.DB.parents
            server.STORE_ID = sidecar.store_id(server.DB)
            server.CACHE = temp / "cache"
            server.CACHE.mkdir()
            server.STATE.update(vecs={}, hashes={})
            assert mem._engine.judged_recall._SHOW[profile, info["model"]["sha256"]] == info["cuts"]["primary"]
            worker = threading.Thread(target=http.serve_forever, daemon=True)
            worker.start()
            try:
                ids, texts = {}, {}
                for fact in source(suite):
                    words = [] if arm == "title_only" else fact["keywords"]
                    title = fact.get("title") or fact["id"]
                    reply = mem.call("fact_store", dict(action="add", origin="said", title=title,
                                     content=fact["content"], keywords=words))
                    assert reply.get("status") == "added", (fact["id"], reply)
                    ids[reply["fact_id"]] = fact["id"]
                records, _, pending = server.sync()
                assert not pending and len(records) == len(ids) == len(source(suite))
                for f in records:
                    items = mem._engine.split_tags(f["tags"])[1]
                    assert bool(items) and (len(items) == 1) == (arm == "title_only")
                    texts[ids[f["fact_id"]]] = server.judge_doc(f["content"], f["tags"])
                assert all(set(texts) == {d["key"] for d in r["docs"]} for r in rows)
                health = sidecar.health(settings["semantic_url"])
                assert health["judge_adapter_sha256"] == info["model"]["sha256"]
                assert health["ok"] and health["device"] == "cuda" and health["judge_profile"] == profile
                results = {}
                for row in rows:
                    k = row["key"]
                    rec = mem.recall(row["q"], agent="benchmark", session_id=k, source="explicit")
                    assert not rec["degraded"], (suite, k, rec["degraded_reason"])
                    shown = [ids[i] for i in rec["fact_ids"]]
                    pointers = [ids[int(i)] for i in re.findall(r"(?m)^#(\d+)=", rec["block"])]
                    results[k] = dict(shown=shown[:5], tail=shown[5:], pointers=pointers,
                                      stages=rec.get("stages"))
                assert len(results) == len(rows)
                metrics = ev.evidence(rows, {k: v["shown"] for k,v in results.items()}, suite)
                metrics["pointers"] = sum(len(v["pointers"]) for v in results.values())
                metrics["off_target_pointers"] = sum(len(set(results[r["key"]]["pointers"]) - set(r["targets"]))
                                                     for r in rows)
                return dict(metrics=metrics, rows=results, docs_sha256=ev.fingerprint(texts))
            finally:
                http.shutdown()
                worker.join()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=scoring.PROFILES)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    profile = args.profile
    assert ev.file_sha(scoring.LOCK) == LOCK_DIGEST
    spec = scoring.verify_freeze()
    assert ev.file_sha(Path(ev.policy.rule.__file__)) == spec["decision_sha256"]
    info = spec["models"][profile]
    fixtures = bundled()
    receipts = ev.load(ev.OUT / "fixtures.json")
    assert all(ev.fingerprint(rows) == receipts["fixtures"][name] for name,rows in fixtures.items())
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="ledger-kw-") as temp:
        root = Path(temp)
        os.environ.update(SEMANTIC_MODEL=str(BGE), SEMANTIC_CACHE=str(root/"empty"), SEMANTIC_DIM="1024")
        scoring.scorer(profile, info["model"])
        import managed_server as server
        server.load_model()
        server.release()
        assert server.STATE["ready"] and server.STATE["judge"] is not None
        for suite in ("synthetic-two-hop", "real-tasks", "synthetic-semantic", "synthetic"):
            rows = fixtures[suite]
            arms = ["full", "title_only"] + (["one_hop"] if suite == "synthetic-two-hop" else [])
            for arm in arms:
                dest = args.out / f"{profile}-{suite}-{arm}.json"
                assert not dest.exists()
                print("RUN", profile, suite, arm, flush=True)
                with tempfile.TemporaryDirectory(dir=root) as work:
                    result = run_one(server, profile, info, suite, rows, arm, Path(work))
                result.update(frozen_sha256=LOCK_DIGEST, profile=profile, suite=suite, arm=arm,
                              inputs_sha256=ev.fingerprint(rows), source_sha256=ev.fingerprint(source(suite)),
                              script_sha256=ev.file_sha(Path(__file__)), model_sha256=info["model"]["sha256"],
                              threshold=info["cuts"]["primary"])
                ev.save(dest, result)
                print(result["metrics"], flush=True)
        print("OK", scoring.device_stats(start))


if __name__ == "__main__":
    main()
