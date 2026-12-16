"""Build offline stores and replay each against one disposable, isolated Ledger sidecar."""

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

from lme_cases import cases, run_cases
from locomo_local import JUDGES, judge
from run import _free_port

from agents_memory_ledger import config, sidecar
from agents_memory_ledger.core import Memory

T = Path(tempfile.gettempdir()) / "aml-cross12"
OUTPUT = Path("results/full-local")
DBROOT = T / "lme-build"


def load_facts(c):
    dest = DBROOT / (c["project"] + ".sqlite")
    if dest.exists():
        return
    with tempfile.TemporaryDirectory() as tmp:
        cfg = config.load(Path(tmp), {})
        mem = Memory(tmp, config.engine_settings(cfg), mapped_facts=False)
        path = mem.provider.store.db_path
        try:
            for key, content in c["facts"].items():
                r = mem.call(
                    "fact_store", {"action": "add", "origin": "said", "title": key, "content": content, "keywords": []}
                )
                if r.get("status") != "added":
                    raise ValueError((key, str(r)[:150]))
        finally:
            mem.close()
        with sqlite3.connect(path) as db:
            assert db.execute("select count(*) from facts").fetchone()[0] == len(c["facts"])
        db.close()
        shutil.copyfile(path, dest.with_suffix(".partial"))
        dest.with_suffix(".partial").replace(dest)


def build(items):
    DBROOT.mkdir(parents=True, exist_ok=True)
    for c in items:
        load_facts(c)
        print(c["project"], len(c["facts"]), flush=True)


def revision_control(items):
    # Explicitly supervised pairing. Only the write contract, never normal retrieval results.
    tests = []
    for c in items:
        if c["abstain"] or len(c["refs"]) != 2:
            continue
        old, new = sorted(c["refs"], key=lambda k: (c["facts"][k + "P0"][:22], int(k.split("T")[1])))
        if any(k + "P1" in c["facts"] for k in (old, new)):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            m = Memory(tmp, mapped_facts=False)
            try:
                first = m.call(
                    "fact_store",
                    {"action": "add", "title": "State", "origin": "said", "content": c["facts"][old + "P0"]},
                )
                fid = first["fact_id"]
                expect = {str(fid): m._versions([fid])[fid]}
                args = {"action": "change", "fact_id": fid, "content": c["facts"][new + "P0"], "expect": expect}
                back = dict(args, content=c["facts"][old + "P0"] + " [old]")
                stale_preview = m.preview("fact_store", back)
                assert stale_preview is None or stale_preview["action"] == "approve", stale_preview
                preview = m.preview("fact_store", args)
                result = m.call("fact_store", args, preview)
                assert not result.get("error"), result
                stale = m.call("fact_store", back, stale_preview)
                now = m.call("fact_store", {"action": "get", "fact_ids": [fid]})["facts"][0]
                tests.append(
                    {
                        "qid": c["qid"],
                        "old": old,
                        "new": new,
                        "revision_advanced": m._versions([fid])[fid] != expect[str(fid)],
                        "latest_visible": now["content"] == args["content"],
                        "stale_code": stale.get("code"),
                    }
                )
            finally:
                m.close()
    assert all(r["revision_advanced"] and r["latest_visible"] and r["stale_code"] == "changed" for r in tests)
    (OUTPUT / "lme-revision-control.json").write_text(json.dumps(tests, indent=1))
    print(len(tests), tests[:2])


def replay(items, models, mode, out):
    setup = judge(mode, models)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = config.load(root, {})
        updates = {
            "recall.semantic_timeout_ms": 5000,
            "models.embedding.mode": "local",
            "models.embedding.url": f"http://127.0.0.1:{_free_port()}",
            "models.embedding.model": str(models / "bge-m3"),
            "models.embedding.command": [sys.executable, "-I", "-B", "-u", "{server}"],
            "models.reranker.enabled": True,
            "models.reranker.model": str(setup["reranker_model"].resolve()),
            "models.reranker.adapter": str(setup["reranker_adapter"].resolve()),
            "models.reranker.profile": setup["reranker_profile"],
            "models.reminder.adapter": str(setup["reminder_adapter"].resolve()),
        }
        if setup["reminder_model"]:
            updates["models.reminder.model"] = str(setup["reminder_model"].resolve())
        (root / "memory.toml").write_text(config.changed(cfg, updates), encoding="utf8")
        cfg = config.load(root, {})
        settings = config.engine_settings(cfg)
        db = Path(settings["db_path"])
        assert root.resolve() in db.resolve().parents
        db.parent.mkdir(exist_ok=True, parents=True)
        url = sidecar.address(cfg)
        store = sidecar.store_id(db)
        process = sidecar.start(cfg)
        assert process is not None
        try:
            end = time.monotonic() + 180
            while time.monotonic() < end:
                state = sidecar.health(url) or {}
                if process.poll() is not None or state.get("error"):
                    raise RuntimeError("sidecar startup failed")
                if state.get("judge") and state.get("store_id") == store:
                    assert state["keep"] and state["device"] == "cuda"
                    assert state.get("judge_profile", "standard") == setup["reranker_profile"], state
                    print("ready", state["device"], "reranker and reminder loaded", flush=True)
                    break
                time.sleep(0.5)
            else:
                raise RuntimeError("no judge")

            def retrieve(project, facts, q):
                src = DBROOT / (project + ".sqlite")
                assert src.is_file()
                with sqlite3.connect(src) as reader, sqlite3.connect(db) as writer:
                    reader.backup(writer)
                    bytext = {text: key for key, text in facts.items()}
                    entries = writer.execute("select fact_id,content,tags from facts").fetchall()
                    ids = {k: bytext[text] for k, text, _ in entries}
                    hashes = {
                        str(k): hashlib.sha256((body + "\x00" + (tags or "")).encode()).hexdigest()[:16]
                        for k, body, tags in entries
                    }
                    assert len(ids) == len(facts)
                reader.close()
                writer.close()
                mem = Memory(root, settings, mapped_facts=False)
                try:
                    for _ in range(10):
                        if sidecar.lacking(url, store, index=True, timeout=60) == 0:
                            break
                    else:
                        raise RuntimeError("incomplete index")
                    assert json.loads((root / "sidecar-cache/hashes.json").read_bytes()) == hashes, project
                    start = time.perf_counter()
                    r = mem.recall(q, agent="benchmark", session_id=project, source="explicit")
                    assert not r["degraded"], r["degraded_reason"]
                    return [ids[k] for k in r["fact_ids"][:5]], (time.perf_counter() - start) * 1000
                finally:
                    mem.close()

            run_cases(items, out, retrieve)
        finally:
            sidecar.stop(process)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("build", "replay", "revision"))
    p.add_argument("--models", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--mode", choices=sorted(JUDGES), default="ledger")
    p.add_argument("--out", type=Path, default=OUTPUT / "lme-ledger.jsonl", help="replay resumes an existing file")
    args = p.parse_args()
    items = cases(T / "longmemeval_s_cleaned.json")[: args.limit]
    if args.action == "replay":
        replay(items, args.models, args.mode, args.out)
    elif args.action == "revision":
        revision_control(items)
    else:
        build(items)
