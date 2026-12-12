"""LoCoMo local peers. See results/local-peers.md."""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import UTC
from pathlib import Path

from locomo_local import prepare


def episodes(root, target, facts):
    import asyncio
    from datetime import datetime

    from graphiti_core.driver.relate_driver import RelateDriver
    from graphiti_core.nodes import EpisodeType, EpisodicNode
    from graphiti_core.search.search_filters import SearchFilters
    from graphiti_core.search.search_utils import episode_fulltext_search

    driver = RelateDriver()
    loop = asyncio.new_event_loop()
    loop.run_until_complete(driver.build_indices_and_constraints())
    for f in facts:
        node = EpisodicNode(
            name=f["id"],
            group_id="demo",
            source=EpisodeType.text,
            content=f["content"],
            source_description="LoCoMo",
            valid_at=datetime.fromisoformat(f["content"][:10]).replace(tzinfo=UTC),
        )
        loop.run_until_complete(node.save(driver))

    def lookup(q):
        hits = loop.run_until_complete(episode_fulltext_search(driver, q, SearchFilters(), ["demo"], limit=5))
        return [h.name for h in hits]

    def close():
        loop.run_until_complete(driver.close())
        loop.close()

    lookup.close = close
    return lookup


def make_memory(root, model):
    os.environ.update(MEM0_DIR=str(root), MEM0_TELEMETRY="false", HF_HUB_OFFLINE="1")
    from mem0 import Memory

    return Memory.from_config(
        {
            "history_db_path": str(root / "history.db"),
            "llm": {"provider": "openai", "config": {"api_key": "unused", "openai_base_url": "http://127.0.0.1:1/v1"}},
            "embedder": {"provider": "huggingface", "config": {"model": model, "embedding_dims": 1024}},
            "vector_store": {"provider": "qdrant", "config": {"path": str(root / "vec"), "embedding_model_dims": 1024}},
        }
    )


def mem0(root, model, facts):
    memory = make_memory(root, model)
    mapping = {}
    for f in facts:
        result = memory.add(f["content"], user_id="demo", infer=False)
        mapping[result["results"][0]["id"]] = f["id"]
    assert len(mapping) == len(facts)

    def lookup(q):
        results = memory.search(q, filters={"user_id": "demo"}, top_k=5)["results"]
        return [mapping[r["id"]] for r in results]

    lookup.close = memory.vector_store.client.close
    return lookup


def engram(root, exe, facts):
    env = dict(os.environ, ENGRAM_DATA_DIR=str(root / "db"))

    def cli(*args):
        return subprocess.check_output([exe, *args], cwd=root, env=env, encoding="utf8")

    cli("save", "template", "example", "--project", "demo")
    cli("export", "seed.json", "--project", "demo")
    seed = json.loads((root / "seed.json").read_bytes())
    template = seed["observations"][0]
    seed["observations"] = [
        dict(template, id=i, sync_id=f"obs-{i:016x}", title=f["id"], content=f["content"])
        for i, f in enumerate(facts, 1)
    ]
    (root / "all.json").write_text(json.dumps(seed), encoding="utf8")
    env["ENGRAM_DATA_DIR"] = str(root / "imported")
    print(cli("import", "all.json"), flush=True)
    cli("export", "check.json", "--project", "demo")
    readback = json.loads((root / "check.json").read_bytes())["observations"]
    assert {o["title"]: o["content"] for o in readback} == {f["id"]: f["content"] for f in facts}
    proc = subprocess.Popen(
        [exe, "mcp"], cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf8"
    )

    def rpc(method, params, rid):
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if rid:
            msg["id"] = rid
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()
        if rid:
            result = json.loads(proc.stdout.readline())
            return result["result"]

    rpc(
        "initialize",
        {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "bench", "version": "1"}},
        1,
    )
    rpc("notifications/initialized", {}, None)
    tools = rpc("tools/list", {}, 2)["tools"]
    print(next(t for t in tools if t["name"] == "mem_search")["inputSchema"], flush=True)

    def lookup(q):
        if mode == "engram-keys":
            terms = re.findall("[a-z]{3,}", q.lower())
            q = (
                " ".join(sorted(dict.fromkeys(terms), key=lambda w: sum(w in f["content"].lower() for f in facts))[:2])
                or q
            )
        args = {"query": q, "project": "demo", "limit": 5, "match_mode": "any" if mode == "engram-any" else "all"}
        response = rpc("tools/call", {"name": "mem_search", "arguments": args}, lookup.rid)
        lookup.rid += 1
        text = response["content"][0]["text"]
        if response.get("isError") or lookup.rid < 6:
            print(text[:250], flush=True)
        assert not response.get("isError"), text
        body = json.loads(text)["result"]
        ids = re.findall(r"(?m)^\[\d+\].*?\b(D\d+:\d+)\b", body)
        assert len(ids) == len(re.findall(r"(?m)^\[\d+\]", body)) <= 5
        return ids

    lookup.rid = 3
    lookup.proc = proc
    return lookup


if __name__ == "__main__":
    _, mode, data, target = sys.argv
    index = int(os.environ.get("LOCOMO_INDEX", "0"))
    fixture = prepare(json.loads(Path(data).read_bytes())[index])
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        factory = episodes if mode == "episodes" else engram if mode.startswith("engram") else mem0
        search = factory(Path(tmp), target, fixture["facts"])
        rows = []
        try:
            search("Caroline")
            for q in fixture["queries"]:
                start = time.perf_counter()
                shown = search(q["text"])
                elapsed = (time.perf_counter() - start) * 1000
                rows.append(
                    {"qid": q["id"], "gold": q["gold"], "category": q["category"], "shown": shown, "ms": elapsed}
                )
        finally:
            if hasattr(search, "close"):
                search.close()
            if hasattr(search, "proc"):
                search.proc.stdin.close()
                search.proc.wait(timeout=10)
        print(sum(bool(set(r["gold"]) & set(r["shown"])) for r in rows))
        Path(f"results/locomo-dated-{index}-{mode}.json").write_text(json.dumps({"mode": mode, "rows": rows}, indent=1))
