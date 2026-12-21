"""Build lexical candidates + transfer bundle, and finalize/verify 3080 pools & scores.

Reuses lexical retrieval and hashing helpers from training/runs/hs-20261220/pools.py.
Never reads acceptance directories or writes outside training/runs/long-20261221/work/.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = HERE / "work"
LONG_DIR = ROOT / "training" / "recall" / "long-20261220"
HS_DIR = ROOT / "training" / "runs" / "hs-20261220"
ADAPTER_E2 = ROOT / "models" / "instinct-2b" / "adapter-24l-e2.safetensors"

if str(HS_DIR) not in sys.path:
    sys.path.insert(0, str(HS_DIR))
import pools as hs_pools  # noqa: E402


def format_turn(turn: dict) -> str:
    """Format one dialogue turn exactly as the product reads long conversations (no keywords)."""
    body = f"{turn['date']} {turn['speaker']}: {turn['text']}"
    note = turn.get("note")
    if note:
        return f"{body} {note}"
    return body


def load_stores() -> list[dict]:
    """Load the 20 training stores and 4 pilot2 dev stores in deterministic order."""
    store_paths = sorted((LONG_DIR / "stores").glob("*.json"))
    pilot2_paths = sorted((LONG_DIR / "pilot2").glob("*.json"))
    assert len(store_paths) == 20, f"Expected 20 files in stores/, found {len(store_paths)}"
    assert len(pilot2_paths) == 4, f"Expected 4 files in pilot2/, found {len(pilot2_paths)}"

    items: list[dict] = []
    seen_ids: set[str] = set()
    for split, paths in (("stores", store_paths), ("pilot2", pilot2_paths)):
        for path in paths:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            sid = data["id"]
            assert sid == path.stem and sid not in seen_ids, f"Invalid or duplicate store id: {sid}"
            seen_ids.add(sid)
            assert len(data["questions"]) == 50, f"Expected 50 questions in {sid}, got {len(data['questions'])}"
            items.append({"split": split, "data": data})
    return items


def prepare() -> None:
    """Compute per-store lexical top-20 and package a SHA-256-verified transfer zip for 3080."""
    WORK.mkdir(parents=True, exist_ok=True)
    loaded = load_stores()

    stores_out: list[dict] = []
    for entry in loaded:
        split = entry["split"]
        store = entry["data"]
        sid = store["id"]
        turns = store["turns"]
        turn_ids = [t["id"] for t in turns]
        docs = [format_turn(t) for t in turns]
        questions = store["questions"]
        q_texts = [q["question"] for q in questions]

        lex_hits = hs_pools._lexical_top20(docs, q_texts)
        q_out = []
        for q, lhits in zip(questions, lex_hits, strict=True):
            q_out.append({
                "qid": q["id"],
                "key": f"{sid}/{q['id']}",
                "type": q["type"],
                "q": q["question"],
                "evidence": list(q["evidence"]),
                "lexical_top20": lhits,
            })
        stores_out.append({
            "store_id": sid,
            "split": split,
            "turn_ids": turn_ids,
            "docs": docs,
            "questions": q_out,
        })
        print(f"[prepare] {split}/{sid}: {len(turns)} turns, {len(q_out)} questions (lexical top-20 done)", flush=True)

    raw_path = WORK / "raw_stores.json"
    raw_path.write_bytes(json.dumps({"stores": stores_out}, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
    print(f"[prepare] wrote {raw_path} ({raw_path.stat().st_size} bytes)", flush=True)

    sem_dir = ROOT / "src" / "agents_memory_ledger" / "engine" / "semantic"
    bundle_files: list[tuple[str, Path]] = [
        ("raw_stores.json", raw_path),
        ("models/instinct-2b/adapter-24l-e2.safetensors", ADAPTER_E2),
        ("training/runs/long-20261221/remote_run.py", HERE / "remote_run.py"),
        ("training/runs/hs-20261220/remote_score.py", HS_DIR / "remote_score.py"),
    ]
    for name in ("managed_server.py", "instinct.py", "wide_judge.py", "reranker_prompt.py"):
        bundle_files.append((f"src/agents_memory_ledger/engine/semantic/{name}", sem_dir / name))

    manifest = {rel: hs_pools.sha_file(path) for rel, path in bundle_files}
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8") + b"\n"

    zip_path = WORK / "transfer.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as zf:
        for rel, path in bundle_files:
            zf.write(path, rel)
        zf.writestr("transfer.json", manifest_bytes)
    print(f"[prepare] wrote {zip_path} ({zip_path.stat().st_size} bytes, sha256={hs_pools.sha_file(zip_path)})", flush=True)


def finalize() -> None:
    """Merge per-model scores into work/scores.json, verify completeness, and print summary stats."""
    raw = json.loads((WORK / "raw_stores.json").read_bytes())
    pools = json.loads((WORK / "pools.json").read_bytes())

    expected_keys = [q["key"] for s in raw["stores"] for q in s["questions"]]
    assert len(expected_keys) == 1200, f"Expected 1200 questions, got {len(expected_keys)}"
    assert set(pools.keys()) == set(expected_keys), "pools.json key mismatch"

    scores: dict[str, dict[str, list[float]]] = {}
    model_stats: dict[str, dict] = {}
    for name in ("base", "e2", "hs"):
        sdata = json.loads((WORK / f"scores_{name}.json").read_bytes())
        assert set(sdata.keys()) == set(expected_keys), f"{name} key mismatch"
        ordered: dict[str, list[float]] = {}
        for k in expected_keys:
            vals = sdata[k]
            assert len(vals) == len(pools[k]), f"{name} length mismatch on {k}: {len(vals)} != {len(pools[k])}"
            assert all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals), f"non-finite in {name}/{k}"
            ordered[k] = [float(v) for v in vals]
        scores[name] = ordered
        stats_path = WORK / f"stats_{name}.json"
        if stats_path.exists():
            model_stats[name] = json.loads(stats_path.read_bytes())

    scores_path = WORK / "scores.json"
    scores_path.write_bytes(json.dumps(scores, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")

    per_store = []
    answerable = 0
    all_in = 0
    none_in = 0
    partial_in = 0
    for s in raw["stores"]:
        sid = s["store_id"]
        turn_set = set(s["turn_ids"])
        sizes = []
        for q in s["questions"]:
            cand = pools[q["key"]]
            assert len(cand) == len(set(cand)), f"Duplicate candidates in {q['key']}"
            assert set(cand) <= turn_set, f"Foreign turn in {q['key']}"
            sizes.append(len(cand))
            ev = q["evidence"]
            if ev:
                answerable += 1
                hits = sum(1 for e in ev if e in cand)
                if hits == len(ev):
                    all_in += 1
                elif hits == 0:
                    none_in += 1
                else:
                    partial_in += 1
        per_store.append({
            "store_id": sid,
            "split": s["split"],
            "turns": len(s["turn_ids"]),
            "pool_min": min(sizes),
            "pool_median": statistics.median(sizes),
            "pool_max": max(sizes),
        })

    summary = {
        "stores_count": len(per_store),
        "questions_count": len(expected_keys),
        "total_pairs": sum(len(pools[k]) for k in expected_keys),
        "answerable_questions": answerable,
        "evidence_all_in_pool": all_in,
        "evidence_partial_in_pool": partial_in,
        "evidence_none_in_pool": none_in,
        "pools_sha256": hs_pools.sha_file(WORK / "pools.json"),
        "scores_sha256": hs_pools.sha_file(scores_path),
        "per_store": per_store,
        "models": model_stats,
    }
    summary_path = WORK / "summary.json"
    summary_path.write_bytes(json.dumps(summary, ensure_ascii=False, indent=2).encode("utf-8") + b"\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in ("prepare", "finalize"):
        raise SystemExit("usage: build_pools.py <prepare|finalize>")
    if sys.argv[1] == "prepare":
        prepare()
    else:
        finalize()


if __name__ == "__main__":
    main()
