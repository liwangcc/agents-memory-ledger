"""Seal two independently reviewed scene manuscripts. No blind acceptance input."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import scenario_data as sd
from scenario_isolate import BGE, verify_isolation
from scenario_keywords import SPEC, load, put, require, save
from task_recall import lines, sha
from v4_data import check_base, file_sha


def token_hash(rows, base):
    from transformers import AutoTokenizer
    import sys
    from scenario_keywords import SOURCE
    sys.path.insert(0, str(SOURCE / "engine/semantic"))
    from reranker_prompt import pair_prefix, sidecar_literals
    check_base(base)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    head, instructions, tail = sidecar_literals()
    prompts = [pair_prefix(head, instructions["strict"], q) + doc + tail for _, q, doc, _ in sd.matrix(rows)]
    tokens = tokenizer(prompts, add_special_tokens=False, verbose=False)["input_ids"]
    require(len(tokens) == len(prompts) and max(map(len, tokens)) <= 512, "invalid training length")
    return dict(sha256=sha(lines(tokens)), maximum=max(map(len, tokens)), count=len(tokens))


def split_rows(drafts):
    plan = {}
    for name in sorted(sd.WRITERS):
        sd.validate(drafts[name], "sealed", name, complete=True)
        plan.update(sd.partition(drafts[name]))
    rows = sum((drafts[k] for k in sorted(drafts)), [])
    stats = sd.validate(rows, "sealed")
    require(len(plan) == len({p["digest"] for p in plan.values()}) == 200, "split collision")
    require(Counter(p["split"] for p in plan.values()) == {"train": 180, "dev": 20}, "split size")
    return rows, plan, stats


def seal(sources, reviews, packets, audit_sha, isolation, isolation_sha, reasons, reasons_sha, base, model, dest):
    receipts = sd.reconcile(sources, packets, audit_sha, reviews)
    require(not receipts["rewrite"], "unresolved scene, rewrite and re-review")
    inputs = {name: digest for name, (_, digest) in sources.items()}
    verify_isolation(isolation, isolation_sha, inputs, model)
    # A matching binary answer alone does not prove that the two reasons agree.
    require(file_sha(reasons) == reasons_sha, "reason audit changed")
    proof = load(reasons)
    require(proof["evidence_sha256"] == sha(lines(receipts["evidence"])) and
            proof["reviewed"] == len(receipts["evidence"]) and not proof["conflict_scenarios"]
            and proof["reviewer"].strip(), "missing or conflicting reason audit")
    drafts = {writer: list(sd.read_lines(path, digest)) for writer, (path, digest) in sources.items()}
    rows, plan, stats = split_rows(drafts)
    encoded = token_hash(rows, base)
    receipt = dict(version="scenario-v1", purpose="training", authors=inputs, stats=stats,
                   reviews={n: d for n, (_, d) in reviews.items()}, reason_audit_sha256=reasons_sha,
                   review_audit_sha256=audit_sha, isolation_sha256=isolation_sha, encoding=encoded,
                   split_seed=0, split_counts={}, schema_sha256=file_sha(sd.SCHEMA),
                   files={}, scripts={f.name: file_sha(f) for f in Path(__file__).parent.glob("scenario_*.py")})
    for name in ("train", "dev"):
        part = [r for r in rows if plan[r["scenario_id"]]["split"] == name]
        receipt["split_counts"][name] = sd.validate(part, "sealed")
    dest.mkdir(parents=True, exist_ok=False)
    put(dest / "rows.jsonl", lines(rows))
    save(dest / "split.json", plan)
    put(dest / "reviews.jsonl", lines(receipts["evidence"]))
    for f in ("rows.jsonl", "split.json", "reviews.jsonl"):
        receipt["files"][f] = file_sha(dest / f)
    save(dest / "manifest.json", receipt)
    return file_sha(dest / "manifest.json")


def expand(folder, expected, split):
    path = folder / "manifest.json"
    require(file_sha(path) == expected and split in {"train", "dev"}, "seal or split mismatch")
    audit = load(path)
    require(audit["purpose"] == "training" and audit["version"] == "scenario-v1" and audit["split_seed"] == 0
            and audit["schema_sha256"] == file_sha(sd.SCHEMA), "wrong purpose or schema")
    for name in ("rows.jsonl", "reviews.jsonl", "split.json"):
        require(file_sha(folder / name) == audit["files"][name], "changed sealed file")
    rows = list(sd.read_lines(folder / "rows.jsonl", audit["files"]["rows.jsonl"]))
    drafts = {writer: [r for r in rows if r["scenario_id"].startswith(code + "-")]
              for writer, code in sd.WRITERS.items()}
    restored, plan, stats = split_rows(drafts)
    require(restored == rows and plan == load(folder / "split.json") and stats == audit["stats"],
            "changed or incomplete scene partition")
    for key, query, document, p in sd.matrix(rows):
        if plan[key[0]]["split"] == split:
            yield "scenario-v1/" + "/".join(key), query, document, int(p["label"] == "YES")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for author in sd.WRITERS:
        for suffix in ("", "-review"):
            parser.add_argument("--" + author + suffix, nargs=2, metavar=("PATH", "SHA256"), required=True)
    for name in ("packets", "isolation", "reasons"):
        parser.add_argument("--" + name, nargs=2, metavar=("PATH", "SHA256"), required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--bge", type=Path, default=BGE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    def hashed(k):
        f, digest = getattr(args, k)
        return Path(f), digest

    print(seal({w: hashed(w) for w in sd.WRITERS}, {w: hashed(w + "_review") for w in sd.WRITERS},
               *hashed("packets"), *hashed("isolation"), *hashed("reasons"), args.base, args.bge, args.out))
