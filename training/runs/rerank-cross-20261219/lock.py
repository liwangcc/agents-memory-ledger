"""Freeze versions, candidates, ordering, tie rule and statistics in plan.json before any pair is scored."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import sys

from common import (BGE, DEPTH, EXTRA, FIXTURES, GROUPS, HS, I2B, I2B_LORA, MICROBATCH, OUT, PILOT, PLAN, Q06,
                    Q06_LORA, ROOT, SUITES, TOP, WARMUP, code_hashes, load, qid, require, save, sha)

HS_SHA = "4a3b0d9a505dd9fe810bfa411e23a45c33d6c6d5801e1b680f390edea7db2782"
RULES = dict(
    candidates="Experiment 1: the frozen 2026-12-18 pools, in fixture order. Experiment 2: same-library BGE-M3 top "
               f"{DEPTH} then BM25 top {DEPTH}, deduplicated by record ID, shared by every group.",
    model_inputs="The query and the candidate body only. Each model adds nothing but its native wrapper. No fusion, "
                 "threshold, second hop, back-fill, extra keywords or source bonus.",
    microbatch=f"At most {MICROBATCH} pairs per forward, in pool order, padded inside the microbatch.",
    warmup=f"The first {WARMUP} questions of each suite are scored once untimed.",
    timing="Per question: tokenization and forward between two torch.cuda.synchronize() calls. p50 and p95 by linear "
           "interpolation. Throughput is pairs over the summed question seconds. Peak memory covers the weights.",
    ranking=f"Raw score descending, ties by candidate ID ascending (string order). The first {TOP} are shown.",
    evidence="LoCoMo counts turn IDs. LongMemEval maps a slice S#T#P# to its turn S#T#: a repeated slice takes a "
             "slot and counts once. LoCoMo questions without evidence labels are reported apart, never as empty.",
    metrics="Hit@1, Hit@5, MRR@5, all evidence in the top five, distinct evidence found, latest evidence (LME), "
            "extra bodies = shown minus distinct evidence found. Subsets: all labelled, a target in the pool, "
            "more than five candidates.",
    abstention="LongMemEval only: AUROC of the per-question maximum score, answerable against unanswerable, ties "
               "counted half, with raw pair counts. No threshold is chosen.",
    paired="Per question gained and lost with an exact two-sided McNemar test. Differences in Hit@5 and MRR@5 with "
           "a paired bootstrap over questions, 10000 resamples, seed 20261219, 95% percentile interval. LoCoMo "
           "also per conversation.",
    pilot=f"The {PILOT} smallest question hashes of each suite. Pass: finite scores of the right length, repeat "
          "difference at most 0.02, no truncation, adapter scores differ from the bare base by a mean of more than "
          "0.1, loaded adapter tensors equal the frozen file, difference to the archived 2026-12-18 logits at most "
          "0.25, gold above non-gold with AUC over 0.5.",
    direction="Higher is more relevant for every group: hs-rerank-1 raw logit, the others yes minus no logit.",
    truncation="hs-rerank-1 truncates at its own 8192 tokens as sentence-transformers does. The causal models are "
               "not truncated, as in the sidecar. Both counts are recorded per run.",
)
ARMS = {
    "hs": "Hindsight hs-rerank-1, sentence-transformers CrossEncoder, FP32, pairs (query, body) as hindsight_api "
          "1.3.2 builds them when no event date and no context were extracted (the local run's case).",
    "hs-date": "Sensitivity only: hs with Hindsight's '[Date: Month DD, YYYY (YYYY-MM-DD)] ' prefix, the date read "
               "from the body's own leading date.",
    "q06-lora": "Qwen3-Reranker-0.6B, BF16, strict prompt, with the frozen 2026-12-18 epoch 3 adapter (sidecar "
                "standard profile).",
    "i2b-base": "Instinct 2B, BF16, strict prompt, no LoRA.",
    "i2b-lora": "The same base, prompt, tokenizer and precision as i2b-base, with the frozen 2026-12-18 epoch 3 "
                "adapter (sidecar instinct-2b-bf16 kernel).",
}


def tree(path):
    return {p.relative_to(path).as_posix(): sha(p) for p in sorted(path.rglob("*")) if p.is_file()}


def build():
    require(not PLAN.exists(), "plan.json exists. Use amend.")
    sys.path[:0] = [str(ROOT / "training"), str(ROOT / "src/agents_memory_ledger/engine/semantic")]
    from score_20261218 import fingerprint
    import instinct
    import shared_base

    meta = ROOT / "results/recall-candidates-20261218/fixtures.json"
    frozen_path = ROOT / "results/recall-candidates-20261218/frozen.json"
    frozen = load(frozen_path)["models"]
    groups = load(FIXTURES)
    prints = {s: fingerprint(groups[s]) for s in SUITES}
    require(prints == {s: load(meta)["fixtures"][s] for s in SUITES}, "fixture fingerprint mismatch")
    pools = {s: {qid(s, r["key"]): [d["key"] for d in r["docs"]] for r in groups[s]} for s in SUITES}
    counts = {s: [len(p), sum(map(len, p.values()))] for s, p in pools.items()}
    require(counts == {"locomo": [1986, 16967], "lme": [102, 1020]}, f"unexpected pool counts {counts}")
    save(OUT / "pools/fixed.json", pools)

    models = dict(hs=tree(HS), q06=tree(Q06), i2b=tree(I2B), bge=tree(BGE),
                  q06_lora=tree(Q06_LORA), i2b_lora=sha(I2B_LORA))
    require(models["hs"]["model.safetensors"] == HS_SHA, "wrong hs-rerank-1 weights")
    require(models["q06"]["model.safetensors"] == shared_base.BASE_SHA256, "wrong Qwen3-Reranker-0.6B base")
    require(all(models["i2b"][k] == v for k, v in instinct._FILES.items()), "wrong Instinct 2B base")
    require(models["q06_lora"]["adapter_model.safetensors"] == frozen["standard"]["model"]["sha256"]
            and frozen["standard"]["model"]["selection"]["epoch"] == 3, "not the frozen 0.6B epoch 3 adapter")
    require(models["i2b_lora"] == frozen["instinct-2b-bf16"]["model"]["sha256"]
            and frozen["instinct-2b-bf16"]["model"]["selection"]["epoch"] == 3, "not the frozen 2B epoch 3 adapter")
    save(PLAN, dict(
        locked_utc=datetime.now(timezone.utc).isoformat(), groups=list(GROUPS), sensitivity=list(EXTRA), arms=ARMS,
        rules=RULES, models=models, amendments=[], code_sha256=code_hashes(),
        task_sha256=sha(ROOT / "training/runs/FABLE-RERANK-20261219.md"),
        inputs=dict(fixtures_file_sha256=sha(FIXTURES), fingerprints=prints, counts=counts,
                    fixed_pool_sha256=sha(OUT / "pools/fixed.json"), frozen_sha256=sha(frozen_path)),
        versions={p: version(p) for p in ("torch", "transformers", "sentence-transformers", "tokenizers",
                                          "safetensors", "numpy")}))
    print("LOCKED", sha(PLAN), counts)


def amend(reason):
    plan = load(PLAN)
    new = code_hashes()
    changed = sorted(k for k in new if plan["code_sha256"].get(k) != new[k])
    require(changed, "no code change to record")
    plan["amendments"].append(dict(utc=datetime.now(timezone.utc).isoformat(), files=changed, reason=reason))
    plan["code_sha256"] = new
    save(PLAN, plan)
    print("AMENDED", changed, sha(PLAN))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amend", metavar="REASON")
    args = parser.parse_args()
    amend(args.amend) if args.amend else build()
