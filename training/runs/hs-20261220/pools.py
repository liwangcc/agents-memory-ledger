"""Build 12/18-sealed train and dev candidate pools for hs-rerank-1 distillation (Section 3.1).

Uses only the 12/18 sealed training and internal dev pairs (30,434 train / 3,339 dev) via training/new_fit.py.
Never reads LoCoMo, LongMemEval, J-H, J-T, or acceptance directories.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = HERE / "work"
SRC = ROOT / "src"
TRAINING = ROOT / "training"

_RE_ZH = re.compile(r"[\u4e00-\u9fff]")
_RE_RU = re.compile(r"[\u0400-\u04ff]")


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha_json(obj) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha_bytes(raw)


def detect_lang(text: str) -> str:
    """Same language rule as training/runs/sidecar-20261220/measure.py languages()."""
    if _RE_ZH.search(text):
        return "zh"
    if _RE_RU.search(text):
        return "ru"
    return "en"


def _source_and_lib(key: str, split: str) -> tuple[str, str]:
    prefix = key.split("/", 1)[0]
    if prefix.startswith("lib_"):
        return "history", prefix
    if prefix == "scenario-v1":
        return "scenario-v1", f"scenario-v1/{key.split('/')[1]}"
    if prefix == "task-v2":
        return "task-v2", f"task-v2/{split}"
    if prefix == "new-20261218":
        return "new-20261218", f"new-20261218/{split}"
    raise ValueError(f"Unexpected training key source: {key}")


def _split_doc_keywords(doc: str) -> tuple[str, str]:
    marker = "\nKeywords: "
    if marker in doc:
        content, _, kw = doc.rpartition(marker)
        return content, f"keywords: {kw}"
    return doc, ""


def _lexical_top20(docs: list[str], queries: list[str]) -> list[list[int]]:
    """Run the product lexical retriever (FactRetriever.search, limit=20) on an isolated store."""
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    from agents_memory_ledger.engine.holographic.retrieval import FactRetriever
    from agents_memory_ledger.engine.holographic.store import MemoryStore

    with tempfile.TemporaryDirectory(prefix="hs-lex-") as tmp:
        store = MemoryStore(Path(tmp) / "store.sqlite")
        try:
            id_to_idx: dict[int, int] = {}
            for idx, doc in enumerate(docs):
                content, tags = _split_doc_keywords(doc)
                fid = store.add_fact(content, category="general", tags=tags)
                id_to_idx[fid] = idx
            retriever = FactRetriever(store)
            results: list[list[int]] = []
            for q in queries:
                hits = retriever.search(q, min_trust=0.0, limit=20)
                results.append([id_to_idx[h["fact_id"]] for h in hits if h["fact_id"] in id_to_idx])
            return results
        finally:
            store.close()


def extract_raw_libraries() -> dict:
    """Decode the 12/18 sealed rows into split-isolated libraries and compute lexical top-20 where N > 60."""
    if str(TRAINING) not in sys.path:
        sys.path.insert(0, str(TRAINING))
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    import new_fit

    ans, rows, info, _ = new_fit.checked(new_fit.BASE)
    assert info["counts"] == {"train": 30434, "dev": 3339}, f"Unexpected counts: {info['counts']}"
    prompts = ans.tokenizer.batch_decode(
        [r.ids for r in rows], skip_special_tokens=False, clean_up_tokenization_spaces=False
    )

    libs: dict[str, dict] = {}
    lib_doc_index: dict[str, dict[str, int]] = defaultdict(dict)
    lib_query_index: dict[str, dict[str, int]] = defaultdict(dict)

    for row, prompt in zip(rows, prompts, strict=True):
        split = "dev" if row.dev else "train"
        source, lib_id = _source_and_lib(row.key, split)
        body = prompt.split("<Query>: ", 1)[1]
        query, rest = body.split("\n<Document>: ", 1)
        doc = rest.split("<|im_end|>", 1)[0]

        if lib_id not in libs:
            libs[lib_id] = {
                "lib_id": lib_id,
                "source": source,
                "split": split,
                "docs": [],
                "queries": [],
            }
        else:
            assert libs[lib_id]["split"] == split, f"Mixed train/dev in {lib_id}"

        dmap = lib_doc_index[lib_id]
        if doc not in dmap:
            dmap[doc] = len(libs[lib_id]["docs"])
            libs[lib_id]["docs"].append(doc)
        didx = dmap[doc]

        qmap = lib_query_index[lib_id]
        if query not in qmap:
            qmap[query] = len(libs[lib_id]["queries"])
            libs[lib_id]["queries"].append({
                "qid": f"{lib_id}#q{len(qmap):04d}",
                "source": source,
                "split": split,
                "lib_id": lib_id,
                "lang": detect_lang(query),
                "q": query,
                "labels": {},
                "keys": [],
            })
        qrec = libs[lib_id]["queries"][qmap[query]]
        # Keep original labels verbatim (never modify labels).
        didx_str = str(didx)
        if didx_str in qrec["labels"]:
            assert qrec["labels"][didx_str] == int(row.target), f"Conflicting label on {row.key}"
        else:
            qrec["labels"][didx_str] = int(row.target)
        qrec["keys"].append(row.key)

    # Precompute product lexical top-20 for libraries with > 60 docs.
    for lib_id in sorted(libs):
        lib = libs[lib_id]
        if len(lib["docs"]) > 60:
            lex = _lexical_top20(lib["docs"], [q["q"] for q in lib["queries"]])
            for qrec, lhits in zip(lib["queries"], lex, strict=True):
                qrec["lexical_top20"] = lhits
            print(f"[pools] lexical top-20 computed for {lib_id}: {len(lib['queries'])} queries, {len(lib['docs'])} docs",
                  flush=True)

    return {
        "encoded_rows_sha256": info["encoded_rows_sha256"],
        "counts": info["counts"],
        "libraries": [libs[k] for k in sorted(libs)],
    }


def finalize_pools(raw: dict, dense_top60: dict[str, list[list[int]]]) -> tuple[dict, dict]:
    """Combine dense top-60 + lexical top-20 (or all docs when N <= 60) into final train/dev pools + stats."""
    pools: dict[str, list[dict]] = {"train": [], "dev": []}
    for lib in raw["libraries"]:
        lib_id = lib["lib_id"]
        n_docs = len(lib["docs"])
        dense_for_lib = dense_top60.get(lib_id)
        if n_docs > 60:
            assert dense_for_lib is not None and len(dense_for_lib) == len(lib["queries"]), \
                f"Missing dense top-60 for {lib_id}"
        for qi, qrec in enumerate(lib["queries"]):
            if n_docs <= 60:
                cand_ids = list(range(n_docs))
            else:
                cand_ids = list(dict.fromkeys([*dense_for_lib[qi][:60], *qrec["lexical_top20"][:20]]))
            pools[lib["split"]].append({
                "qid": qrec["qid"],
                "source": qrec["source"],
                "split": qrec["split"],
                "lib_id": lib_id,
                "lang": qrec["lang"],
                "q": qrec["q"],
                "doc_ids": cand_ids,
                "docs": [lib["docs"][i] for i in cand_ids],
                "labels": [qrec["labels"].get(str(i)) for i in cand_ids],
                "has_orig_pos": any(qrec["labels"].get(str(i)) == 1 for i in cand_ids),
            })

    stats = compute_stats(pools)
    payload = {
        "encoded_rows_sha256": raw["encoded_rows_sha256"],
        "train": pools["train"],
        "dev": pools["dev"],
    }
    return payload, stats


def _dist(sizes: list[int]) -> dict:
    s = sorted(sizes)
    n = len(s)
    return {
        "min": s[0],
        "p50": s[n // 2],
        "p95": s[int(0.95 * (n - 1))],
        "max": s[-1],
        "mean": round(sum(s) / n, 2),
        "total_pairs": sum(s),
    }


def compute_stats(pools: dict[str, list[dict]]) -> dict:
    """Compute Section 3.1 per-split, per-source query counts, pool size distributions, and zh/en/ru counts."""
    out = {}
    for split in ("train", "dev"):
        rows = pools[split]
        by_src = defaultdict(list)
        for r in rows:
            by_src[r["source"]].append(r)
        sources = {}
        for src in sorted(by_src):
            sub = by_src[src]
            langs = Counter(r["lang"] for r in sub)
            sources[src] = {
                "queries": len(sub),
                "pool_sizes": _dist([len(r["docs"]) for r in sub]),
                "languages": {"zh": langs["zh"], "en": langs["en"], "ru": langs["ru"]},
                "queries_with_orig_pos_in_pool": sum(1 for r in sub if r["has_orig_pos"]),
            }
        langs_all = Counter(r["lang"] for r in rows)
        out[split] = {
            "queries": len(rows),
            "pool_sizes": _dist([len(r["docs"]) for r in rows]),
            "languages": {"zh": langs_all["zh"], "en": langs_all["en"], "ru": langs_all["ru"]},
            "queries_with_orig_pos_in_pool": sum(1 for r in rows if r["has_orig_pos"]),
            "sources": sources,
        }
    return out


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    raw = extract_raw_libraries()
    out_path = WORK / "raw_libraries.json"
    out_path.write_bytes(json.dumps(raw, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
    print(f"[pools] wrote {out_path} ({out_path.stat().st_size} bytes, sha256={sha_file(out_path)})", flush=True)


if __name__ == "__main__":
    main()
