"""Deterministic grouping, batching, preregistration, and 3080 bundle export for long-20261221.

Reuses group-20261220/plan.py without modifying any archived file.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = HERE / "work"
OUT = ROOT / "results/recall-candidates-20261221"
PLAN = OUT / "plan.json"
OLD_PLAN = ROOT / "results/recall-candidates-20261220/plan.json"
GROUPS_JSONL = WORK / "groups.jsonl"
GROUPS_SHA = WORK / "groups.sha256"
OLD_BASE_SCORES = WORK / "old_base_scores.json"

GROUP_20261220 = ROOT / "training/runs/group-20261220"
if str(GROUP_20261220) not in sys.path:
    sys.path.insert(0, str(GROUP_20261220))
import plan as gplan  # noqa: E402


def sha_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise SystemExit("STOP: " + msg)


def long_group_key(key: str) -> tuple[str, str]:
    if key.startswith("long-20261221/"):
        return "long-20261221", key.rsplit("/", 1)[0]
    return gplan.group_key(key)


def groups_long(rows) -> dict[tuple[str, str], list[int]]:
    result: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        result[long_group_key(row.key)].append(i)
    return result


def stats_long(rows) -> dict:
    sources: dict[str, list[list[int]]] = defaultdict(list)
    for (source, _), ids in groups_long(rows).items():
        sources[source].append(ids)
    return {
        s: dict(
            pairs=sum(map(len, query)),
            queries=len(query),
            multi=sum(len(ids) > 1 for ids in query),
            mixed=sum(len({rows[i].target for i in ids}) == 2 for ids in query),
            sizes=dict(sorted(Counter(map(len, query)).items())),
        )
        for s, query in sorted(sources.items())
    }


def batches_long(rows, epoch: int) -> list[list[list[int]]]:
    """Exact same grouping & bin-packing algorithm as group-20261220/plan.py."""
    rng = random.Random(epoch)
    units: list[list[int]] = []
    for ids in groups_long(rows).values():
        yes, no = ([i for i in ids if rows[i].target == label] for label in (1, 0))
        rng.shuffle(yes)
        rng.shuffle(no)
        if len(ids) <= 16:
            parts = [yes + no]
        else:
            assert len(ids) <= 32
            left = min(16, max(1, round(16 * len(yes) / len(ids)))) if yes else 0
            left = max(left, 16 - len(no))
            if len(yes) > 1 and len(no) > 1:
                left = min(15, len(yes) - 1, left)
            parts = [yes[:left] + no[:16 - left], yes[left:] + no[16 - left:]]
        for part in parts:
            rng.shuffle(part)
            units.append(part)
    rng.shuffle(units)
    units.sort(key=lambda x: -len(x))
    by_free: dict[int, list[list[list[int]]]] = defaultdict(list)
    for unit in units:
        fit = next((k for k in range(len(unit), 17) if by_free[k]), None)
        batch = by_free[fit].pop() if fit else []
        batch.append(unit)
        by_free[16 - sum(map(len, batch))].append(batch)
    plan = [b for k in sorted(by_free) for b in by_free[k]]
    for b in plan:
        rng.shuffle(b)
    rng.shuffle(plan)
    assert all(1 <= sum(map(len, b)) <= 16 for b in plan)
    assert sorted(i for b in plan for unit in b for i in unit) == list(range(len(rows)))
    return plan


def chunk_base_top_is_pos(ys: list[int], base_vals: list[float]) -> bool:
    """True iff mixed chunk and all items tied for max base score are positive (order-invariant)."""
    if not (0 < sum(ys) < len(ys)):
        return False
    m = max(base_vals)
    return all(y == 1 for y, b in zip(ys, base_vals, strict=True) if b == m)


def details_long(rows, plans, base_scores: dict[str, float] | None = None) -> list[dict]:
    out = []
    for e, plan in enumerate(plans, 1):
        ranked = 0
        kl_active = 0
        for b in plan:
            for unit in b:
                ys = [rows[i].target for i in unit]
                if len(set(ys)) == 2:
                    ranked += 1
                    if base_scores is not None:
                        bvals = [base_scores[rows[i].key] for i in unit]
                        if chunk_base_top_is_pos(ys, bvals):
                            kl_active += 1
        rec = dict(
            epoch=e,
            steps=len(plan),
            batches=dict(sorted(Counter(sum(map(len, b)) for b in plan).items())),
            ranked_chunks=ranked,
            sha256=gplan.digest([[[rows[i].key for i in unit] for unit in b] for b in plan]),
        )
        if base_scores is not None:
            rec["kl_active_chunks"] = kl_active
        out.append(rec)
    return out


@dataclass
class LongRow:
    ids: list[int]
    target: int
    task: str
    kind: str
    key: str
    dev: bool


def load_new_groups(answers) -> tuple[list[LongRow], list[LongRow], dict[str, float], dict]:
    import train as t

    expected_sha = GROUPS_SHA.read_text(encoding="utf-8").strip().lower()
    actual_sha = sha_file(GROUPS_JSONL)
    require(actual_sha == expected_sha, f"groups.jsonl sha mismatch: {actual_sha} != {expected_sha}")

    raw_groups = [json.loads(line) for line in GROUPS_JSONL.read_bytes().splitlines() if line.strip()]
    train_rows: list[LongRow] = []
    dev_rows: list[LongRow] = []
    base_scores: dict[str, float] = {}
    max_tok = {"train": 0, "dev": 0}
    over_512 = {"train": 0, "dev": 0}
    dev_groups_meta: list[dict] = []

    for g in raw_groups:
        sp = g["split"]
        require(sp in ("train", "dev"), f"unexpected split {sp}")
        q = g["q"]
        docs = g["docs"]
        prompts = [t.judge_prompt(q, d["text"], "strict") for d in docs]
        encoded = answers.tokenizer(prompts, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        g_keys = []
        g_y = []
        g_base = []
        for d, ids in zip(docs, encoded, strict=True):
            if len(ids) > max_tok[sp]:
                max_tok[sp] = len(ids)
            if len(ids) > 512:
                over_512[sp] += 1
            key = f"long-20261221/{g['key']}/{d['id']}"
            require(key not in base_scores, f"duplicate key {key}")
            bval = float(d["base"])
            require(math.isfinite(bval), f"nonfinite base score on {key}")
            base_scores[key] = bval
            row = LongRow(ids=ids, target=int(d["y"]), task="judge", kind=g["type"], key=key, dev=(sp == "dev"))
            if sp == "train":
                train_rows.append(row)
            else:
                dev_rows.append(row)
            g_keys.append(key)
            g_y.append(int(d["y"]))
            g_base.append(bval)
        if sp == "dev":
            dev_groups_meta.append({"key": g["key"], "type": g["type"], "keys": g_keys, "y": g_y, "base": g_base})

    require(over_512["train"] == 0 and over_512["dev"] == 0, f"inputs > 512 tokens: {over_512}")
    meta = {
        "groups_jsonl_sha256": actual_sha,
        "train_groups": sum(1 for g in raw_groups if g["split"] == "train"),
        "dev_groups": sum(1 for g in raw_groups if g["split"] == "dev"),
        "train_pairs": len(train_rows),
        "dev_pairs": len(dev_rows),
        "max_tokens": max_tok,
        "over_512": over_512,
        "dev_groups_meta": dev_groups_meta,
    }
    return train_rows, dev_rows, base_scores, meta


def row_digest(rows) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update(f"{r.key}\t{r.target}\t{','.join(map(str, r.ids))}\n".encode("utf-8"))
    return h.hexdigest()


def extract_gates_1_to_3(old_gates_verbatim: str) -> str:
    idx = old_gates_verbatim.find("**线 4")
    require(idx > 0, "could not locate line 4 in old gates_verbatim")
    return old_gates_verbatim[:idx].strip()


def build_plan_and_bundle() -> None:
    sys.path.insert(0, str(ROOT / "training"))
    sys.path.insert(0, str(ROOT / "src"))
    import recall_20261218 as old

    require(OLD_BASE_SCORES.exists(), f"missing {OLD_BASE_SCORES}; run score_old_base.py first")
    old_plan = json.loads(OLD_PLAN.read_bytes())

    answers, old_rows, _, _, old_data = old.inputs("2b")
    old_train = [r for r in old_rows if not r.dev]
    old_dev = [r for r in old_rows if r.dev]
    require(old_data["encoded_rows_sha256"] == old_plan["encoded"], "old encoded drift")

    # Verify batches_long matches gplan.batches identically on old_train.
    for ep in range(3):
        require(batches_long(old_train, ep) == gplan.batches(old_train, ep), f"batches_long mismatch on old_train ep {ep}")

    old_base_obj = json.loads(OLD_BASE_SCORES.read_bytes())
    require(old_base_obj["encoded_train_sha256"] == old_plan["encoded"]["train"], "old_base_scores encoded mismatch")
    old_base_map: dict[str, float] = old_base_obj["scores"]

    new_train, new_dev, new_base_map, new_meta = load_new_groups(answers)
    all_base_scores = {**old_base_map, **new_base_map}

    full_train = old_train + new_train
    l0_plans = [batches_long(new_train, ep) for ep in range(3)]
    full_plans = [batches_long(full_train, ep) for ep in range(3)]

    # Verify every mixed chunk in full_plans has finite base scores.
    for ep, pl in enumerate(full_plans, 1):
        for b in pl:
            for unit in b:
                ys = [full_train[i].target for i in unit]
                if len(set(ys)) == 2:
                    for i in unit:
                        k = full_train[i].key
                        require(k in all_base_scores and math.isfinite(all_base_scores[k]), f"missing base score {k} ep {ep}")

    l0_sched = details_long(new_train, l0_plans, new_base_map)
    full_sched = details_long(full_train, full_plans, all_base_scores)

    encoded_hashes = {
        "old_train": old_plan["encoded"]["train"],
        "old_dev": old_plan["encoded"]["dev"],
        "new_train": row_digest(new_train),
        "new_dev": row_digest(new_dev),
        "full_train": row_digest(full_train),
    }

    # Write encoded bundle for 3080 training (self-contained, SHA-256 verified).
    bundle_data = {
        "encoded_hashes": encoded_hashes,
        "old_train": [{"key": r.key, "target": int(r.target), "kind": r.kind, "ids": r.ids} for r in old_train],
        "new_train": [{"key": r.key, "target": int(r.target), "kind": r.kind, "ids": r.ids} for r in new_train],
        "old_dev": [{"key": r.key, "target": int(r.target), "kind": r.kind, "ids": r.ids} for r in old_dev],
        "new_dev": [{"key": r.key, "target": int(r.target), "kind": r.kind, "ids": r.ids} for r in new_dev],
        "new_dev_groups": new_meta["dev_groups_meta"],
        "base_scores": all_base_scores,
        "l0_plans": l0_plans,
        "full_plans": full_plans,
    }
    encoded_path = WORK / "train_encoded.json"
    encoded_path.write_bytes(json.dumps(bundle_data, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
    encoded_bundle_sha = sha_file(encoded_path)

    plan_doc = {
        "date": "2026-12-21",
        "version": "judge-20261221-v1",
        "model": old_plan["model"],
        "prompt_sha256": old_plan["prompt_sha256"],
        "shared": {
            "alpha": 16,
            "dropout": 0,
            "epochs": 3,
            "grad_accum": 1,
            "gradient_checkpointing": True,
            "init": "fresh",
            "logits_to_keep": 1,
            "lr": 0.0002,
            "max_tokens": 512,
            "micro_batch": 16,
            "optimizer": "AdamW",
            "precision": "bf16",
            "rank": 16,
            "readings": ["strict"],
            "schedule": "constant",
            "seed": 0,
            "target_modules": ["gate_proj", "up_proj", "down_proj"],
            "version": "judge-20261221-v1",
            "warmup": 0,
            "weight_decay": 0,
        },
        "candidates": {
            "L1": {
                "run": "judge-instinct-2b-20261221-1",
                "data": "old+new",
                "steps": sum(s["steps"] for s in full_sched),
                "w_group": 0.25,
                "w_pair": 0,
                "w_kl": 0,
                "selectable": True,
            },
            "L2": {
                "run": "judge-instinct-2b-20261221-2",
                "data": "old+new",
                "steps": sum(s["steps"] for s in full_sched),
                "w_group": 0.25,
                "w_pair": 0,
                "w_kl": 0.25,
                "kl_tie_rule": "all items tied for max base score in chunk must be positive (order-invariant)",
                "selectable": True,
            },
        },
        "diagnostic": {
            "L0": {
                "run": "judge-instinct-2b-20261221-0",
                "data": "new_only",
                "steps": sum(s["steps"] for s in l0_sched),
                "w_group": 0.25,
                "w_pair": 0,
                "w_kl": 0,
                "selectable": False,
                "note": "Diagnostic only (new train groups only, no old data). Trained 3 epochs; epoch 3 reported on dev and Gates 1-3 (paired vs base and vs frozen winner), never selected or deployed.",
            }
        },
        "data_hashes": {
            "groups_jsonl": new_meta["groups_jsonl_sha256"],
            "old_base_scores": sha_file(OLD_BASE_SCORES),
            "train_encoded": encoded_bundle_sha,
            "encoded_rows": encoded_hashes,
        },
        "data_counts": {
            "train_by_source": stats_long(full_train),
            "train_new_only": stats_long(new_train),
            "dev_old": stats_long(old_dev),
            "dev_new": {
                "groups": new_meta["dev_groups"],
                "pairs": new_meta["dev_pairs"],
                "mixed": sum(1 for g in new_meta["dev_groups_meta"] if 0 < sum(g["y"]) < len(g["y"])),
                "all_neg": sum(1 for g in new_meta["dev_groups_meta"] if sum(g["y"]) == 0),
                "max_tokens": new_meta["max_tokens"]["dev"],
            },
            "train_new_max_tokens": new_meta["max_tokens"]["train"],
            "over_512": new_meta["over_512"],
        },
        "schedule": {
            "L0": l0_sched,
            "L1_L2": full_sched,
        },
        "selection_verbatim": (
            "L1 和 L2 的六个候选轮各在开发集上打分（L0 不在其中）。"
            "选择分数 = dev 里有正例的组的首正例 MRR（整池，分数降序、同分按池内顺序）"
            "+ 旧内部开发 147 个混合组的首正例 MRR − 0.10 × 旧内部开发 3,339 对的逐对二元对数损失。"
            "取最高的一轮。平手依次取：dev 首位排对的组多、损失低、轮次早、L1。"
            "选出唯一一个候选轮，冻结，之后才看第 6 节。"
        ),
        "gates_verbatim": extract_gates_1_to_3(old_plan["gates_verbatim"]),
        "gates_1_to_3": {
            "line1_ranking": {
                "pools": ["fixed", "wide"],
                "suite": "locomo",
                "hit1_net_min": -15,
                "hit5_net_min": -8,
                "mrr5_ci_low_min": -0.005,
                "binding_precision": "bf16",
                "bootstrap_iters": 10000,
                "bootstrap_seed": 20261219,
            },
            "line2_extra_text": {
                "pool": "wide",
                "suite": "locomo",
                "max_extra_fraction": 0.59,
                "binding_precision": "bf16",
            },
            "line3_abstention": {
                "pool": "fixed",
                "suite": "lme",
                "auroc_min": 0.93,
                "binding_precision": "bf16",
            },
            "base_bf16_sanity": {
                "locomo_fixed_hit1": 1022,
                "locomo_wide_hit1": 1062,
            },
        },
        "reference_hashes": {
            "results/recall-candidates-20261220/plan.json": sha_file(OLD_PLAN),
            "training/runs/group-20261220/plan.py": sha_file(GROUP_20261220 / "plan.py"),
            "training/runs/group-20261220/fit_group.py": sha_file(GROUP_20261220 / "fit_group.py"),
            "models/instinct-2b/adapter-24l-e2.safetensors": sha_file(ROOT / "models/instinct-2b/adapter-24l-e2.safetensors"),
        },
    }

    OUT.mkdir(parents=True, exist_ok=True)
    PLAN.write_bytes(json.dumps(plan_doc, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n")
    print(f"[plan] wrote {PLAN} (sha256={sha_file(PLAN)})", flush=True)
    print(f"[plan] L0 steps={plan_doc['diagnostic']['L0']['steps']} L1/L2 steps={plan_doc['candidates']['L1']['steps']}", flush=True)
    print(f"[plan] L0 sched={l0_sched}", flush=True)
    print(f"[plan] L1/L2 sched={full_sched}", flush=True)


def export_train_zip() -> None:
    require(PLAN.exists() and (WORK / "train_encoded.json").exists(), "run build first")
    sem_dir = ROOT / "src/agents_memory_ledger/engine/semantic"
    tr_dir = ROOT / "training"
    bundle_files: list[tuple[str, Path]] = [
        ("train_encoded.json", WORK / "train_encoded.json"),
        ("results/recall-candidates-20261221/plan.json", PLAN),
        ("training/runs/long-20261221/fit_long.py", HERE / "fit_long.py"),
        ("training/runs/long-20261221/plan_long.py", HERE / "plan_long.py"),
        ("training/runs/group-20261220/fit_group.py", GROUP_20261220 / "fit_group.py"),
        ("training/runs/group-20261220/plan.py", GROUP_20261220 / "plan.py"),
    ]
    for name in (
        "fit_20261218.py", "recall_20261218.py", "train.py", "keeping/lora.py",
        "scenario_keywords.py", "scenario_train.py", "scenario_data.py", "scenario_fit.py",
        "new_fit.py", "new_recall.py", "task_recall.py", "v4_data.py", "profile_replay.py",
    ):
        bundle_files.append((f"training/{name}", tr_dir / name))
    for name in ("reranker_prompt.py", "instinct.py", "managed_server.py", "wide_judge.py", "judged_recall.py"):
        bundle_files.append((f"src/agents_memory_ledger/engine/semantic/{name}", sem_dir / name))
    pkg_dir = ROOT / "src/agents_memory_ledger"
    for name in ("__init__.py", "deciding.py", "keeping.py", "user_input.py"):
        bundle_files.append((f"src/agents_memory_ledger/{name}", pkg_dir / name))

    manifest = {rel: sha_file(path) for rel, path in bundle_files}
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    zip_path = WORK / "train_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as zf:
        for rel, path in bundle_files:
            zf.write(path, rel)
        zf.writestr("transfer.json", manifest_bytes)
    print(f"[bundle] wrote {zip_path} ({zip_path.stat().st_size} bytes, sha256={sha_file(zip_path)})", flush=True)


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in ("build", "bundle"):
        raise SystemExit("usage: plan_long.py <build|bundle>")
    if sys.argv[1] == "build":
        build_plan_and_bundle()
    else:
        export_train_zip()


if __name__ == "__main__":
    main()
