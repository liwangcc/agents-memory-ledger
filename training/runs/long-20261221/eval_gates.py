"""Export public fixtures (LoCoMo + LongMemEval fixed/wide), score on 3080, and compute Gates 1-3.

Reuses metrics from training/runs/rerank-cross-20261219/metrics.py and gap_stats from
training/runs/group-20261220/summary.py.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
import tempfile
import time
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = HERE / "work"
OUT = ROOT / "results/recall-candidates-20261221"
DEVICE = "NVIDIA GeForce RTX 3080"
MIB = 2**20


def sha_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise SystemExit("STOP: " + msg)


def export_public() -> None:
    sys.path.insert(0, str(ROOT / "training/runs/rerank-cross-20261219"))
    import common

    WORK.mkdir(parents=True, exist_ok=True)
    files: list[tuple[str, Path]] = []
    for stage in ("fixed", "wide"):
        data = common.rows(stage)
        require(set(data) == {"locomo", "lme"}, f"unexpected suites in {stage}")
        for batch in data.values():
            require(all(set(r) == {"qid", "q", "docs"} for r in batch), f"unexpected fields in {stage}")
        p = WORK / f"public_{stage}.json"
        p.write_bytes(json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
        files.append((f"public_{stage}.json", p))
        pool_path = common.OUT / f"pools/{stage}.json"
        files.append((f"pools/{stage}.json", pool_path))
    files.append(("eval_gates.py", HERE / "eval_gates.py"))
    files.append(("rerank_plan.json", common.PLAN))

    manifest = {rel: sha_file(path) for rel, path in files}
    zip_path = WORK / "public_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as zf:
        for rel, path in files:
            zf.write(path, rel)
        zf.writestr("public_transfer.json", json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8") + b"\n")
    print(f"[export-public] wrote {zip_path} ({zip_path.stat().st_size} bytes, sha256={sha_file(zip_path)})", flush=True)


def score_one(tag: str, precision: str, adapter_arg: str, work_root: Path, base_2b_dir: str) -> None:
    import torch

    require(precision in ("bf16", "int8"), f"bad precision {precision}")
    require(torch.cuda.is_available() and torch.cuda.get_device_name() == DEVICE, "wrong CUDA device")

    manifest = json.loads((work_root / "public_transfer.json").read_bytes())
    for rel, expected in manifest.items():
        require(sha_file(work_root / rel) == expected, f"public transfer hash mismatch: {rel}")

    sem_dir = work_root / "src/agents_memory_ledger/engine/semantic"
    if str(sem_dir) not in sys.path:
        sys.path.insert(0, str(sem_dir))
    import instinct

    base_path = Path(base_2b_dir)
    for name, digest in instinct._FILES.items():
        require(sha_file(base_path / name) == digest, f"base hash mismatch: {name}")

    adapter_path = None if adapter_arg == "NONE" else Path(adapter_arg)
    adapter_sha = sha_file(adapter_path) if adapter_path else None
    profile = f"instinct-2b-{precision}"
    microbatch = 12
    warmup = 2

    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"pub-{tag}-") as tmp:
        os.environ.update(
            SEMANTIC_DB=str(Path(tmp) / "unused.sqlite"),
            SEMANTIC_STORE_ID="offline",
            SEMANTIC_DEVICE="cuda",
            SEMANTIC_JUDGE_PROFILE=profile,
            SEMANTIC_LOG="",
            SEMANTIC_JUDGE_MODEL=str(base_path),
            SEMANTIC_JUDGE_ADAPTER=str(adapter_path) if adapter_path else "",
            SEMANTIC_KEEP_ADAPTER="",
            SEMANTIC_KEEP_MODEL="",
        )
        import managed_server as server

        server.STATE["window"] = instinct.BATCH[profile]
        if adapter_path:
            from unittest.mock import patch
            with patch.dict(instinct._ADAPTERS, {adapter_sha: 24}):
                server.STATE["judge"] = instinct.judge(profile, str(base_path), str(adapter_path))
        else:
            require(precision == "bf16", "base scoring uses bf16")
            model, tok = instinct._load(str(base_path))
            server.STATE["judge"] = instinct._compact(model, tok, [2083, 9405])
        warm = server.judge_scores("warmup", ["warmup"] * 2, "strict")["strict"]
        require(len(warm) == 2 and all(math.isfinite(x) for x in warm), "warmup failed")
        require(not Path(server.DB).exists(), "unexpected store access")

    load_s = time.monotonic() - t0
    print(f"[pub:{tag}] loaded {profile} in {load_s:.1f}s", flush=True)

    out_dir = work_root / "public_scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    protocol_sha = sha_file(work_root / "rerank_plan.json")

    for stage in ("fixed", "wide"):
        t_stage = time.monotonic()
        groups = json.loads((work_root / f"public_{stage}.json").read_bytes())
        pools = json.loads((work_root / f"pools/{stage}.json").read_bytes())
        if stage == "wide":
            pools = pools["pools"]
        scores: dict[str, dict[str, list[float]]] = {}
        times: dict[str, dict[str, float]] = {}
        for suite, batch in groups.items():
            scores[suite], times[suite] = {}, {}
            for n, r in enumerate(batch[:warmup] + batch):
                docs = [v for _, v in r["docs"]]
                k = r["qid"]
                require([key for key, _ in r["docs"]] == pools[suite][k], f"candidate drift {stage}/{suite}/{k}")
                torch.cuda.synchronize()
                tick = time.perf_counter()
                vals: list[float] = []
                for pos in range(0, len(docs), microbatch):
                    chunk = docs[pos:pos + microbatch]
                    out = server.judge_scores(r["q"], chunk, "strict")["strict"]
                    require(len(out) == len(chunk) and all(math.isfinite(x) for x in out), f"bad score {stage}/{suite}/{k}")
                    vals.extend(float(x) for x in out)
                torch.cuda.synchronize()
                if n < warmup:
                    continue
                times[suite][k] = time.perf_counter() - tick
                scores[suite][k] = vals
                if (n - warmup + 1) % 400 == 0 or (n - warmup + 1) == len(batch):
                    print(f"[pub:{tag}] {stage} {suite} {n - warmup + 1}/{len(batch)} elapsed={time.monotonic()-t_stage:.1f}s", flush=True)
        out_path = out_dir / f"{tag}-{stage}.json"
        rec = {
            "tag": tag,
            "precision": precision,
            "adapter_sha256": adapter_sha,
            "protocol": protocol_sha,
            "scores": scores,
            "seconds": times,
            "device": {
                "device": DEVICE,
                "elapsed_seconds": round(time.monotonic() - t_stage, 2),
                "load_seconds": round(load_s, 2),
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / MIB, 2),
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / MIB, 2),
            },
        }
        out_path.write_bytes(json.dumps(rec, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
        print(f"[pub:{tag}] wrote {out_path.name} ({rec['device']['elapsed_seconds']}s, sha={sha_file(out_path)})", flush=True)


def check_base_sanity(scores_dir: Path) -> None:
    sys.path.insert(0, str(ROOT / "training/runs/rerank-cross-20261219"))
    import common
    import metrics as m

    gold = m.golds()
    for stage, expected_hit1 in (("fixed", 1022), ("wide", 1062)):
        pools = json.loads((common.OUT / f"pools/{stage}.json").read_bytes())
        pools = pools.get("pools", pools)
        raw = json.loads((scores_dir / f"base-bf16-{stage}.json").read_bytes())
        g, pool, s = gold["locomo"], pools["locomo"], raw["scores"]["locomo"]
        ids = sorted(q for q in g if g[q]["targets"])
        judged = {q: m.judge("locomo", g[q], m.order(pool[q], s[q])) for q in ids}
        tot = m.total(list(judged.values()))
        print(f"[base-sanity] {stage}: hit1={tot['hit1']} (expected {expected_hit1}) hit5={tot['hit5']} mrr={tot['mrr']:.6f}", flush=True)
        require(tot["hit1"] == expected_hit1, f"3080 BF16 base Hit@1 mismatch on {stage}: {tot['hit1']} != {expected_hit1}")
    print("[base-sanity] PASSED (fixed=1022, wide=1062)", flush=True)


def summarize(scores_dir: Path) -> None:
    for p in (
        ROOT / "training/runs/rerank-cross-20261219",
        ROOT / "training/runs/pipeline-20261219",
        ROOT / "training/runs/group-20261220",
        ROOT / "training",
        ROOT / "src",
    ):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import common
    import metrics as m
    import summary as gsum

    frozen = json.loads((OUT / "frozen.json").read_bytes())
    gold = m.golds()
    models = ("base-bf16", "winner-bf16", "winner-int8", "L0-bf16")

    stages_out = {}
    changes_out = {}
    judged_cache: dict[str, dict[str, dict[str, dict]]] = {}

    for stage in ("fixed", "wide"):
        pools = json.loads((common.OUT / f"pools/{stage}.json").read_bytes())
        pools = pools.get("pools", pools)
        loaded = {name: json.loads((scores_dir / f"{name}-{stage}.json").read_bytes()) for name in models}
        stages_out[stage] = {}
        changes_out[stage] = {}
        judged_cache[stage] = {}
        for suite in common.SUITES:
            g, pool = gold[suite], pools[suite]
            ids = sorted(q for q in g if g[q]["targets"])
            rows = {}
            changes_out[stage][suite] = {}
            judged_cache[stage][suite] = {}
            for name in models:
                s = loaded[name]["scores"][suite]
                require(s.keys() == g.keys() and all(len(s[q]) == len(pool[q]) > 0 and all(map(math.isfinite, s[q])) for q in g),
                        f"{name} {stage} {suite} coverage")
                judged = {q: m.judge(suite, g[q], m.order(pool[q], s[q])) for q in ids}
                judged_cache[stage][suite][name] = judged
                row = rows[name] = {"total": m.total(list(judged.values())), "device": loaded[name]["device"]}
                if suite == "lme":
                    row["top"] = m.auroc([max(s[q]) for q in ids], [max(s[q]) for q in g if g[q]["abstain"]])
                else:
                    row["ties"] = m.tie_bounds(suite, g, pool, s, ids)
                    row["median_max"] = {
                        label: median(max(s[q]) for q in ids if bool(set(pool[q]) & g[q]["targets"]) == inside)
                        for label, inside in (("in_pool", True), ("missing", False))
                    }
                    if stage == "wide":
                        row["gap"] = gsum.gap_stats(g, pool, s)
                if name != "base-bf16":
                    base_j = judged_cache[stage][suite]["base-bf16"]
                    row["vs_base"] = m.paired(judged, base_j, ids)
                    for key in ("hit1", "hit5", "full"):
                        pair = row["vs_base"][key]
                        pair["net"] = pair["gained"] - pair["lost"]
                    if suite == "locomo":
                        row["net_by_conversation"] = {
                            k: [sum(judged[q][k] - base_j[q][k] for q in ids if g[q]["conv"] == str(i)) for i in range(10)]
                            for k in ("hit1", "hit5")
                        }
                    changes_out[stage][suite][name] = {
                        q: [base_j[q]["first"], judged[q]["first"]]
                        for q in ids
                        if base_j[q]["first"] != judged[q]["first"]
                    }
            # Pair L0-bf16 vs winner-bf16
            l0_vs_win = m.paired(judged_cache[stage][suite]["L0-bf16"], judged_cache[stage][suite]["winner-bf16"], ids)
            for key in ("hit1", "hit5", "full"):
                l0_vs_win[key]["net"] = l0_vs_win[key]["gained"] - l0_vs_win[key]["lost"]
            rows["L0-bf16"]["vs_winner"] = l0_vs_win
            stages_out[stage][suite] = rows

    # Record cross-host BF16 base comparison (3080 vs 4060 archived i2b-base).
    base_4060_check = {}
    for stage in ("fixed", "wide"):
        pools = json.loads((common.OUT / f"pools/{stage}.json").read_bytes())
        pools = pools.get("pools", pools)
        ref_scores = m.scores(stage, "i2b-base")["scores"]
        base_4060_check[stage] = {}
        for suite in common.SUITES:
            g, pool = gold[suite], pools[suite]
            ids = sorted(q for q in g if g[q]["targets"])
            ref_j = {q: m.judge(suite, g[q], m.order(pool[q], ref_scores[suite][q])) for q in ids}
            base_4060_check[stage][suite] = {
                "total": m.total(list(ref_j.values())),
                "winner_bf16_vs_4060_base": {
                    k: (
                        {**v, "net": v["gained"] - v["lost"]} if isinstance(v, dict) and "gained" in v else v
                    )
                    for k, v in m.paired(judged_cache[stage][suite]["winner-bf16"], ref_j, ids).items()
                },
                "L0_bf16_vs_4060_base": {
                    k: (
                        {**v, "net": v["gained"] - v["lost"]} if isinstance(v, dict) and "gained" in v else v
                    )
                    for k, v in m.paired(judged_cache[stage][suite]["L0-bf16"], ref_j, ids).items()
                },
            }

    def eval_gates(name: str) -> dict:
        checks = {}
        sig_better = []
        for stage in ("fixed", "wide"):
            p = stages_out[stage]["locomo"][name]["vs_base"]
            checks[stage] = {
                "hit1": p["hit1"]["net"] >= -15,
                "hit5": p["hit5"]["net"] >= -8,
                "mrr": p["mrr"][1] >= -0.005,
            }
            for suite in ("locomo", "lme"):
                ps = stages_out[stage][suite][name]["vs_base"]
                for k in ("hit1", "hit5", "full"):
                    if ps[k]["net"] > 0 and ps[k]["p"] < 0.05:
                        sig_better.append(f"{stage}/{suite}/{k} (net=+{ps[k]['net']}, p={ps[k]['p']:.4g})")
                if ps["mrr"][1] > 0:
                    sig_better.append(f"{stage}/{suite}/mrr (diff=+{ps['mrr'][0]:.5f}, CI=[{ps['mrr'][1]:.5f}, {ps['mrr'][2]:.5f}])")
        g = stages_out["wide"]["locomo"][name]["gap"]
        auc = stages_out["fixed"]["lme"][name]["top"]["auroc"]
        passed = [
            all(all(v.values()) for v in checks.values()),
            bool(g["attained"] and g["fraction"] <= 0.59),
            bool(auc >= 0.93),
        ]
        return {
            "binding": name == "winner-bf16",
            "ranking": checks,
            "extra_fraction": g["fraction"],
            "lme_fixed_auroc": auc,
            "passed": passed,
            "all_three_passed": all(passed),
            "significantly_better_than_base": sig_better,
        }

    report = {
        "frozen_sha256": sha_file(OUT / "frozen.json"),
        "winner": frozen["winner"],
        "diagnostic_L0": frozen["diagnostic_L0"],
        "base_4060_check": base_4060_check,
        "stages": stages_out,
        "gates": {name: eval_gates(name) for name in ("winner-bf16", "winner-int8", "L0-bf16")},
        "score_hashes": {
            f"{name}-{stage}.json": sha_file(scores_dir / f"{name}-{stage}.json")
            for name in models
            for stage in ("fixed", "wide")
        },
    }
    (OUT / "summary.json").write_bytes(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n")
    (OUT / "changes.json").write_bytes(json.dumps(changes_out, ensure_ascii=False, indent=1, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n")
    print("[summary] GATES:", json.dumps(report["gates"], indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    if len(sys.argv) == 2 and sys.argv[1] == "export":
        export_public()
    elif len(sys.argv) == 7 and sys.argv[1] == "score-one":
        score_one(sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5]), sys.argv[6])
    elif len(sys.argv) == 3 and sys.argv[1] == "check-base":
        check_base_sanity(Path(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == "summarize":
        summarize(Path(sys.argv[2]))
    else:
        raise SystemExit("usage: eval_gates.py export | score-one <tag> <bf16|int8> <adapter|NONE> <work_root> <base_2b_dir> | check-base <dir> | summarize <dir>")


if __name__ == "__main__":
    main()
