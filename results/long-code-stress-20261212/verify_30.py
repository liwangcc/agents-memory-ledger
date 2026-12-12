"""Verify the unified 30-task long-code stress suite against pinned Git objects and dual tokenizers."""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tiktoken

HERE = Path(__file__).resolve().parent
REFS = {
    "mathagent": "61c9e75d0d4af4bd5368a63306a2dc32a4fa78ee",
    "agents-memory-ledger": "7a9f6a1b8386e68e3c1463de00380087b41e0a47",
}
BANK_SHA256 = "00389636ef64b18037d8c485578b1cd167a36b6db520cd3b888d7188cc9feb6e"
ENCODINGS = ("o200k_base", "cl100k_base")


def check(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def load_blobs(root: Path, ref: str, paths: set[str]) -> dict[str, tuple[str, str]]:
    tree = set(subprocess.check_output(["git", "-C", str(root), "ls-tree", "-rz", "--name-only", ref]).decode().split("\0"))
    keys = sorted(paths)
    check(all(p in tree and p.endswith(".py") for p in keys), f"Missing paths in {ref}: {sorted(paths - tree)}")
    req = "".join(f"{ref}:{p}\n" for p in keys).encode()
    raw = subprocess.check_output(["git", "-C", str(root), "cat-file", "--batch"], input=req)
    stream = io.BytesIO(raw)
    out = {}
    for p in keys:
        oid, kind, length = stream.readline().split()
        data = stream.read(int(length))
        check(kind == b"blob" and stream.read(1) == b"\n", f"Bad blob: {p}")
        out[p] = (oid.decode(), data.decode("utf-8"))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=Path.cwd())
    parser.add_argument("--mathagent", type=Path)
    args = parser.parse_args()
    roots = {
        "agents-memory-ledger": args.ledger,
        "mathagent": args.mathagent or args.ledger.resolve().parent / "mathagent-dev",
    }

    bank_bytes = (HERE / "shared_memory_bank_60.json").read_bytes()
    check(hashlib.sha256(bank_bytes).hexdigest() == BANK_SHA256, "shared_memory_bank_60.json checksum mismatch")
    bank = json.loads(bank_bytes)
    facts = {f["id"]: f for f in bank["facts"]}
    check(len(facts) == 60, "Expected 60 unique facts")

    suite = json.loads((HERE / "long_code_stress_30_unified.json").read_text(encoding="utf-8"))
    tasks = suite["tasks"]
    check(len(tasks) == 30, f"Expected 30 tasks, got {len(tasks)}")

    # Verify per-author quotas
    by_author = collections.defaultdict(list)
    for t in tasks:
        by_author[t["author"]].append(t)
    check(set(by_author) == {"gemini", "claude", "gpt"}, f"Unexpected authors: {set(by_author)}")
    for author, ts in by_author.items():
        check(collections.Counter(t["type"] for t in ts) == {"must_apply": 4, "poison_reject": 4, "clean_abstain": 2},
              f"Bad quota for {author}")

    # Verify all 21 target facts covered exactly once
    targets = {f["id"] for f in bank["facts"] if f["role"] == "target"}
    all_expected = [fid for t in tasks for fid in t["expected_fact_ids"]]
    check(len(all_expected) == len(set(all_expected)) == len(targets), "Duplicate or missing target fact")
    check(set(all_expected) == targets, f"Target mismatch: {targets ^ set(all_expected)}")

    # Verify blobs and dual tiktoken lengths
    enc = {k: tiktoken.get_encoding(k) for k in ENCODINGS}
    token_cache: dict[tuple[str, str], dict[str, int]] = {}
    for repo, ref in REFS.items():
        needed = {p for t in tasks if t["repo"] == repo for p in t["context_files"]}
        blobs = load_blobs(roots[repo], ref, needed)
        for p, (_oid, text) in blobs.items():
            token_cache[(repo, p)] = {
                "bytes": len(text.encode("utf-8")),
                **{k: len(e.encode_ordinary(text)) for k, e in enc.items()},
            }

    summary = {"total_tasks": 30, "all_in_100k_150k_both": True, "targets_covered": len(targets), "authors": {}}
    for author in ("gemini", "claude", "gpt"):
        o_vals, c_vals, echoes = [], [], {}
        for t in by_author[author]:
            r, ps = t["repo"], t["context_files"]
            check(len(ps) == len(set(ps)) and 3 <= len(ps) <= 10, f"Bad context_files on {t['id']}")
            pos, neg = t["expected_fact_ids"], t["poison_fact_ids"]
            check(not (set(pos) & set(neg)) and bool(neg), f"Overlap or empty poison on {t['id']}")
            check(all(facts[i]["repo"] == r for i in pos + neg), f"Cross-repo fact ID on {t['id']}")
            check(all(facts[i]["module"] in ps for i in pos), f"Target module missing in context_files on {t['id']}")
            for pat in t["must_include"] + t["must_not_include"]:
                check(not re.search(pat, ""), f"Empty-matching regex on {t['id']}: {pat}")
            e = [pat for pat in t["must_include"] if re.search(pat, t["prompt"])]
            if e:
                echoes[t["id"]] = e
            o_sum = sum(token_cache[(r, p)]["o200k_base"] for p in ps)
            c_sum = sum(token_cache[(r, p)]["cl100k_base"] for p in ps)
            check(100_000 <= o_sum <= 150_000 and 100_000 <= c_sum <= 150_000,
                  f"Out of 100K-150K range on {t['id']}: o200k={o_sum}, cl100k={c_sum}")
            check(t["approx_context_tokens"] == o_sum, f"approx_context_tokens mismatch on {t['id']}")
            o_vals.append(o_sum)
            c_vals.append(c_sum)
        summary["authors"][author] = {
            "count": len(by_author[author]),
            "o200k_range": [min(o_vals), max(o_vals)],
            "cl100k_range": [min(c_vals), max(c_vals)],
            "prompt_echoes": echoes,
        }

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
