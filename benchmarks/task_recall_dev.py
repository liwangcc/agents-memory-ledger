"""Score a synthetic task-recall development set through an isolated Ledger service.

Run with the project's interpreter. Pass --models-from to copy local embedding and reranker settings
from an existing data directory. The benchmark always uses its own database and loopback ports.
These cases are for development. Use independently written cases for a training acceptance set.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import socket
import tempfile
import time

from agents_memory_ledger import client, config


def configure(folder: Path, models_from: Path) -> None:
    source = config.load(models_from)
    if source.values["models"]["embedding"]["mode"] != "local":
        raise ValueError("--models-from must have local embeddings configured")
    benchmark = config.load(folder)
    models = benchmark.values["models"]
    for name in ("embedding", "reranker"):
        models[name].update(source.values["models"][name])
        for key in ("model", "adapter"):
            if models[name].get(key):
                models[name][key] = str(source.file(models[name][key]))
    if not models["embedding"]["command"]:
        raise ValueError("--models-from must define a command for starting the isolated sidecar")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        models["embedding"]["url"] = f"http://127.0.0.1:{listener.getsockname()[1]}"
    benchmark.values["recall"]["semantic_timeout_ms"] = source.values["recall"]["semantic_timeout_ms"]
    benchmark.values["lifecycle"]["idle_seconds"] = 240
    benchmark.path.write_text(config.render(benchmark.values), encoding="utf-8")


def request(service: dict, method: str, route: str, body: dict | None = None) -> dict:
    status, result = client.call(service, method, route, body, timeout=15)
    if status != 200:
        raise RuntimeError(f"{route} returned HTTP {status}: {result}")
    return result


def wait_for_models(service: dict) -> None:
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        semantic = request(service, "GET", "/v1/diagnostics")["semantic"]
        if semantic["state"] == "ready":
            return
        if semantic["state"] not in {"starting", "indexing"}:
            raise RuntimeError(f"Isolated sidecar is {semantic['state']}: {semantic.get('detail', '')}")
        time.sleep(2)
    raise RuntimeError("Isolated sidecar did not become ready")


def score(service: dict, cases: list[dict], semantic: bool) -> dict:
    ids = {}
    for case in cases:
        added = request(service, "POST", "/v1/tools/call", {
            "tool": "fact_store", "args": {"action": "add", "origin": "said", "title": case["id"],
                                           "content": case["fact"], "keywords": [case["fact"].split()[0]]},
        })["result"]
        ids[case["id"]] = added["fact_id"]
    if semantic:
        wait_for_models(service)

    summary = {"cases": len(cases), "applicable_full": 0, "applicable_pointer_only": 0,
               "out_of_scope_full": 0, "out_of_scope_pointer_only": 0, "unrelated_full": 0, "degraded": 0}
    rows = []
    for case in cases:
        target = ids[case["id"]]
        for label in ("applies", "out_of_scope"):
            recall = request(service, "POST", "/v1/recall", {
                "prompt": case[label], "source": "person", "session_id": f"{case['id']}:{label}",
            })
            full = set(re.findall(r"(?m)^- #(\d+) \[", recall["block"]))
            pointers = set(re.findall(r"(?m)^\s*#(\d+)=", recall["block"]))
            target_full = str(target) in full
            target_pointer = str(target) in pointers and not target_full
            prefix = "applicable" if label == "applies" else "out_of_scope"
            summary[f"{prefix}_full"] += target_full
            summary[f"{prefix}_pointer_only"] += target_pointer
            summary["unrelated_full"] += len(full - ({str(target)} if label == "applies" else set()))
            summary["degraded"] += recall["degraded"]
            rows.append({"id": case["id"], "query": label, "target_full": target_full,
                         "target_pointer_only": target_pointer, "stages": recall["stages"]})
    return {"summary": summary, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-from", type=Path, help="Existing Ledger data directory supplying local model settings")
    args = parser.parse_args()
    cases = json.loads(Path(__file__).with_name("task-recall-dev.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="ledger-task-recall-") as temp:
        folder = Path(temp)
        if args.models_from:
            configure(folder, args.models_from)
        service = client.ensure(folder)
        try:
            print(json.dumps(score(service, cases, semantic=args.models_from is not None), indent=2))
        finally:
            client.stop(folder)


if __name__ == "__main__":
    main()
