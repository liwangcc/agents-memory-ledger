"""Local evidence retrieval on snap-research/locomo data/locomo10.json."""

import hashlib
import json
import os
import re
import sqlite3
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

from run import run
from run_holographic import run_holographic

# Ledger modes: recall adapter and reranker profile. Their Instinct base is AML_BENCH_INSTINCT; the 4B also needs AML_BENCH_HS.
JUDGES = {
    "ledger": ("models/recall-lora/adapter.safetensors", "standard"),
    "ledger-2b-int8": ("models/instinct-2b/adapter-24l-mlp-e2.safetensors", "instinct-2b-int8"),
    "ledger-2b-bf16": ("models/instinct-2b/adapter-24l-e2.safetensors", "instinct-2b-bf16"),
    "ledger-2b-e3-int8": ("results/recall-full-20261215/2b/e3.safetensors", "instinct-2b-int8"),
    "ledger-4b-int4": ("", "instinct-4b-int4"),  # packed with its adapter: training/pack_instinct.py
}


def judge(mode, models):
    """A Ledger mode's reranker settings as run()'s keyword arguments; 2B keeps the 0.6B base for the reminder."""
    adapter, profile = JUDGES[mode]
    small = models / "Qwen3-Reranker-0.6B"
    base = small if profile == "standard" else Path(os.environ["AML_BENCH_INSTINCT"])
    return dict(reranker_model=base, reranker_adapter=Path(adapter), reranker_profile=profile,
                reminder_adapter=Path("models/keep-lora"), reminder_model=None if profile == "standard" else small)


def prepare(sample, raw=False):
    facts, ids, queries = [], {}, []
    notes = {}
    for session in sample["observation"].values():
        for entries in session.values():
            for note, ref in entries:
                notes.setdefault(str(ref), []).append(note)
    for key, turns in sample["conversation"].items():
        if not re.fullmatch(r"session_\d+", key):
            continue
        group = []
        date = datetime.strptime(sample["conversation"][key + "_date_time"].split(" on ")[1], "%d %B, %Y")
        for turn in turns:
            line = turn["speaker"] + ": " + turn["text"]
            if not raw:
                ref = turn["dia_id"]
                line = re.sub(r"(?i)\byesterday\b", f"yesterday ({(date - timedelta(days=1)).date()})", line)
                body = f"{date.date()} {line} " + " ".join(notes.get(ref, []))
                facts.append({"id": ref, "content": body.strip()[:499].replace("\u200d", ""), "keywords": []})
                ids[ref] = ref
                continue
            if len(group) == 3 or sum(map(len, group)) + len(line) > 485:
                group = []
            if not group:
                facts.append({"id": turn["dia_id"], "keywords": []})
            group.append(line)
            facts[-1]["content"] = " ".join(group)
            ids[turn["dia_id"]] = facts[-1]["id"]
    for i, q in enumerate(sample["qa"]):
        ev = q["evidence"]
        if not raw or (q["category"] != 5 and ev and all(e in ids for e in ev)):
            if not all(e in ids for e in ev) or q["category"] == 5:
                ev = []
            queries.append(
                {"id": str(i), "text": q["question"], "gold": sorted({ids[e] for e in ev}), "category": q["category"]}
            )
    return {"facts": facts, "queries": queries}


def search(mode, fixture, models):
    if mode in JUDGES:
        setup = judge(mode, models)
        with tempfile.TemporaryDirectory() as tmp:
            receipt = run(
                Path(tmp),
                fixture,
                1,
                semantic_python=Path(sys.executable),
                embedding_model=models / "bge-m3",
                **setup,
            )
            print(receipt["semantic"])
            assert receipt["semantic"]["judge_loaded"]
            assert receipt["semantic"]["judge_profile"] == setup["reranker_profile"], receipt["semantic"]
            return receipt["rows"]
    if mode == "holo":
        return run_holographic(fixture, with_keywords=False, embedding_model=models / "bge-m3")[0]
    facts, queries = fixture["facts"], fixture["queries"]
    if mode == "bge":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(str(models / "bge-m3"), local_files_only=True)
        vec = model.encode([f["content"] for f in facts], normalize_embeddings=True, batch_size=8)
        rows = []
        for q in queries:
            start = time.perf_counter()
            rank = (vec @ model.encode(q["text"], normalize_embeddings=True)).argsort()[::-1]
            rows.append(
                {
                    "qid": q["id"],
                    "shown": [facts[i]["id"] for i in rank[:5]],
                    "ms": (time.perf_counter() - start) * 1000,
                }
            )
        return rows
    assert mode == "fts"
    db = sqlite3.connect(":memory:")
    db.execute("create virtual table docs using fts5(id UNINDEXED, body, tokenize='porter unicode61')")
    db.executemany("insert into docs values (?,?)", [(f["id"], f["content"]) for f in facts])
    rows = []
    for q in queries:
        terms = " OR ".join(f'"{w}"' for w in re.findall(r"\w+", q["text"]))
        hits = db.execute("select id from docs where docs match ? order by rank,rowid limit 5", (terms,))
        rows.append({"qid": q["id"], "shown": [r[0] for r in hits]})
    db.close()
    return rows


def main():
    _, data, models, mode, index = sys.argv
    raw = Path(data).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
    sample = json.loads(raw)[int(index.removeprefix("raw"))]
    fixture = prepare(sample, raw=index.startswith("raw"))
    print(len(fixture["facts"]), len(fixture["queries"]), flush=True)
    rows = search(mode, fixture, Path(models))
    for row, q in zip(rows, fixture["queries"], strict=True):
        assert row["qid"] == q["id"]
        row.update(gold=q["gold"], category=q["category"])
    out = {
        "sha256": sha,
        "index": int(index.removeprefix("raw")),
        "mode": mode,
        "chunks": len(fixture["facts"]),
        "rows": rows,
    }
    tag = "" if index.startswith("raw") else "dated-"
    Path(f"results/locomo-{tag}{out['index']}-{mode}.json").write_text(json.dumps(out, indent=1), encoding="utf8")
    print(sum(bool(set(r["gold"]) & set(r["shown"])) for r in rows))


if __name__ == "__main__":
    main()
