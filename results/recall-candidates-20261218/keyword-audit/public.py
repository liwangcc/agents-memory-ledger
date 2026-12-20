"""Restore Ledger retrieval with public input only and the frozen BF16 candidate. WSL, no installed service."""
from contextlib import closing
import argparse
import os
from pathlib import Path
import re
import threading
import tempfile
import time
from paired import LOCK_DIGEST, BGE, Memory, config, sidecar, ev, scoring
from fixtures_20261218 import LOCO
from locomo_local import prepare
from lme_cases import cases

PROFILE = "instinct-2b-bf16"


def packs(temp, groups, suites):
    """Yield separate stores. The service sees only the fact list, then one query string at a time."""
    if "locomo" in suites:
        path = temp / "aml-locomo10.json"
        assert ev.file_sha(path) == LOCO
        for index, sample in enumerate(ev.load(path)):
            source = prepare(sample)
            docs = [(f["id"], f["id"], f["content"], []) for f in source["facts"]]
            rows = [r for r in groups["locomo"] if r["key"].startswith(f"{index}/")]
            assert [(f"{index}/"+q["id"], q["text"], q["gold"]) for q in source["queries"]] == [
                (r["key"], r["q"], r["targets"]) for r in rows]
            yield "locomo", str(index), docs, rows
    if "lme" in suites:
        byid = {r["key"]:r for r in groups["lme"]}
        for c in cases(temp / "aml-cross12/longmemeval_s_cleaned.json"):
            row = byid[c["qid"]]
            assert row["q"] == c["q"] and row["targets"] == ([] if c["abstain"] else sorted(set(c["refs"])))
            docs = [(k,k,v,[]) for k,v in c["facts"].items()]
            yield "lme", c["project"], docs, [row]
    if "pmb" in suites:
        path = temp / "aml-new-20261218-pmb/fixtures/beliefs.seed.json"
        assert ev.file_sha(path) == "d6ae1c270faba0e8bf2bc0eb4527cd008d481c451a9cd557b5ab85f918fe33f3"
        rows = groups["pmb"]
        for aliases in (False, True):
            docs = []
            for b in ev.load(path):
                if b["user_id"] != "test-user" or b.get("pinned"):
                    continue
                terms = b.get("aliases") or []
                text = " ".join(p for p in [b["canonical_name"], *terms, b["content"], b.get("why_it_matters")] if p)
                docs.append((b["_id"], b["canonical_name"], text, terms if aliases else []))
            assert len(docs) == 24
            assert all({d["key"]:d["doc"] for d in r["docs"]} == {k:s for k,_,s,_ in docs} for r in rows)
            yield "pmb", "aliases" if aliases else "title", docs, rows


def measure(server, url, temp, info, suite, docs, questions):
    settings = config.engine_settings(config.load(temp, {}))
    settings.update(semantic_enabled=True, semantic_url=url, semantic_judge=True, semantic_judge_model=server.JUDGE,
                    semantic_two_hop=True, semantic_timeout_ms=5000 if suite=="lme" else 3000)
    with closing(Memory(temp, settings, mapped_facts=False)) as mem:
        server.DB = Path(mem.provider.store.db_path).resolve()
        assert temp.resolve() in server.DB.parents and mem.provider._two_hop
        server.STORE_ID = sidecar.store_id(server.DB)
        server.CACHE = temp/"index"
        server.CACHE.mkdir()
        server.STATE.update(vecs={}, hashes={})
        ids = {}
        for key, title, content, words in docs:
            resp = mem.call("fact_store",dict(action="add", title=title, content=content, keywords=words, origin="said"))
            assert resp.get("status")=="added", (key,resp.get("status"),resp.get("code"))
            ids[resp["fact_id"]] = key
        records, _, pending = server.sync()
        server.release()
        assert not pending and len(records)==len(docs)==len(ids)
        health = sidecar.health(url)
        assert health["judge_adapter_sha256"]==info["model"]["sha256"] and health["judge_profile"]==PROFILE
        assert health["ok"] and health["device"]=="cuda" and health["facts_indexed"]==len(docs)
        assert mem._engine.judged_recall._SHOW[PROFILE,health["judge_adapter_sha256"]]==info["cuts"]["primary"]
        saved = {}
        original = mem.provider.transport
        def trace(route, request, timeout):
            resp = original(route, request, timeout)
            if route=="/judge":
                assert resp["judge_profile"]==PROFILE and resp["judge_adapter_sha256"]==info["model"]["sha256"]
                key = "second" if request.get("scores_only") else "first"
                assert key not in turn
                turn[key] = [ids[f["fact_id"]] for f in resp["facts"] if "strict" in f]
                if key=="first":
                    turn["base"] = [ids[i] for i in request["ids"]]
            return resp
        mem.provider.transport = trace
        kept = mem.provider._two_hop_expand
        def expansion(*args, **kwargs):
            extra = kept(*args, **kwargs)
            turn["added"] = [ids[i] for i in extra]
            return extra
        mem.provider._two_hop_expand = expansion
        for n,(qid,text) in enumerate(questions,1):
            turn = {}
            result = mem.recall(text, agent="benchmark", session_id=qid, source="explicit")
            assert not result["degraded"], (qid, result["degraded_reason"])
            shown = [ids[i] for i in result["fact_ids"]]
            ptr = [ids[int(i)] for i in re.findall(r"(?m)^#(\d+)=",result["block"])]
            assert set(shown)<=set(turn.get("first",[]))|set(turn.get("second",[])), (qid, result.get("stages"))
            saved[qid] = dict(shown=shown[:5], tail=shown[5:], pointers=ptr, stages=result.get("stages"), **turn)
            if n%100==0:
                print("questions",n,flush=True)
        assert len(saved)==len(questions)
        return saved


def main():
    p=argparse.ArgumentParser()
    p.add_argument("temp",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("suites",choices=["locomo","lme","pmb"],nargs="+")
    a=p.parse_args()
    assert ev.file_sha(scoring.LOCK)==LOCK_DIGEST
    spec=scoring.verify_freeze()
    assert ev.file_sha(Path(ev.policy.rule.__file__))==spec["decision_sha256"]
    info=spec["models"][PROFILE]
    groups=ev.fixtures(a.temp/"ledger-eval-20261218/fixtures.json")
    a.dest.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    with tempfile.TemporaryDirectory(prefix="ledger-public-") as work:
        root=Path(work)
        os.environ.update(SEMANTIC_MODEL=str(BGE), SEMANTIC_CACHE=str(root/"empty"),SEMANTIC_DIM="1024")
        scoring.scorer(PROFILE,info["model"])
        import managed_server as server
        server.load_model()
        server.release()
        assert server.STATE["ready"] and server.STATE["judge"] is not None
        with server.ThreadingHTTPServer(("127.0.0.1",0), server.Handler) as http:
            url=f"http://127.0.0.1:{http.server_port}"
            worker=threading.Thread(target=http.serve_forever,daemon=True)
            worker.start()
            try:
                for suite, unit, docs, rows in packs(a.temp,groups,a.suites):
                    path=a.dest/f"{suite}-{unit}.json"
                    sig=dict(script_sha256=ev.file_sha(Path(__file__)),frozen_sha256=LOCK_DIGEST,
                             profile=PROFILE,adapter=info["model"]["sha256"],cut=info["cuts"]["primary"],
                             docs=ev.fingerprint(docs),inputs=ev.fingerprint(rows),n=len(docs))
                    if path.exists():
                        old=ev.load(path)
                        assert old["signature"]==sig and set(old["rows"])=={r["key"] for r in rows}
                        continue
                    print("BEGIN",suite,unit,len(docs),len(rows),flush=True)
                    with tempfile.TemporaryDirectory(dir=root) as temp:
                        scores=measure(server,url,Path(temp),info,suite,docs,[(r["key"],r["q"]) for r in rows])
                    metrics=ev.evidence(rows,{k:r["shown"] for k,r in scores.items()},suite)
                    ev.save(path,dict(signature=sig,metrics=metrics,rows=scores))
                    print("DONE",suite,unit,metrics["hit"],metrics["extra"],round(time.monotonic()-start,1),flush=True)
            finally:
                http.shutdown()
                worker.join()
        print("OK",scoring.device_stats(start),flush=True)


if __name__=="__main__":
    main()
