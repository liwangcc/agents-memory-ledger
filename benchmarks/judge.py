"""python benchmarks/judge.py BASE ADAPTER [--recall-race PATH] [--baseline PATH]

Replays the original N=10 J-H/J-T protocol. The external recall-race pack supplies the
synthetic stores, queries and archive labels. The task probe's archived sidecar metadata
is in judge-task-candidates.json because those 36 queries are outside the main pack.
"""

import argparse
from datetime import datetime
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
import train
from v4_data import (BASE_SHA, LEGACY_SHA, MERGED_SHA, MIXED, PARITY_FIELDS, check_base,
                     file_sha)

sys.path.insert(0, str(train.SEMANTIC))
import judged_recall as rule


def load(path):
    return json.loads(path.read_bytes())


def rid(row):
    return "|".join(row[field] for field in ("set", "lang", "qid"))


def cases(race):
    sys.path.insert(0, str(race))
    import pack

    p = pack.load()
    labels = load(race / "pack/labels.json")
    inventory = {
        rid(json.loads(line))
        for f in (race / "vs-official/rows/kw").glob("*.jsonl")
        for line in f.read_bytes().splitlines()
    }
    base_rows = {
        rid(r): r
        for f in (race / "pack/base_rows").glob("*.jsonl")
        for r in map(json.loads, f.read_bytes().splitlines())
    }
    raw = load(race / "round2/scores.json")["rows"]
    fixture = load(Path(__file__).with_name("judge-task-candidates.json"))
    task_path = race / "round2/task_probe.json"
    assert hashlib.sha256(task_path.read_bytes()).hexdigest() == fixture["task_probe_sha256"]
    tasks = load(task_path)
    rows = []

    def add(key, group, query, base, ask, targets, ok, features, store):
        fact = {f["key"]: f for f in store.facts}
        docs = []
        for k, cos, rank, word, allowed in features:
            f = fact[k]
            doc = f["content"] + ("\nKeywords: " + ", ".join(f["keywords"]) if f["keywords"] else "")
            docs.append(dict(key=k, doc=doc, cos=cos, rank=rank, words=bool(word), addable=bool(allowed)))
        rows.append(dict(key=key, group=group, q=query, base=base, ask=ask, targets=targets, ok=ok, docs=docs))

    for r in p.rows:
        key = rid(vars(r))
        if key not in inventory:
            continue
        s = p.stores[r.store]
        cosine = s.vec["ct"] @ r.qvec
        ranks = {s.keys[j]: n for n, j in enumerate(np.argsort(-cosine))}
        sources = base_rows[key]["sources"]
        ask = bool(r.worth_asking and not r.greeting)
        features = [
            (
                k,
                float(cosine[s.keys.index(k)]),
                ranks[k],
                "words" in sources.get(str(s.fact_id[k]), []),
                k not in r.names_refuse and s.recallable[k],
            )
            for k in raw[key]
            if k in r.base or (ask and ranks[k] < 10)
        ]
        dev = r.set == "synthetic_zh" or (r.set == "household" and labels[key]["split"] == "dev")
        add(key, "dev" if dev else "test", r.q, r.base, ask, labels[key]["targets"], [], features, s)
    for t in tasks["tasks"] + tasks["none"]:
        key = "task:" + t["id"]
        info = fixture["task_rows"][key]
        add(
            key,
            "tasks",
            t["q"],
            info["base"],
            info["ask"],
            t.get("must", []),
            t.get("ok", []),
            info["candidates"],
            p.stores[tasks["store"]],
        )
    assert [sum(r["group"] == g for r in rows) for g in ("test", "dev", "tasks")] == [360, 258, 36]
    assert sum(bool(r["targets"]) for r in rows if r["group"] == "test") == 165
    assert sum(len(r["targets"]) for r in rows if r["group"] == "tasks") == 25
    return rows, fixture["decision_model_original_coefficients"]


def legacy_adapter(model, directory):
    path = directory / "adapter.safetensors"
    if file_sha(path) != LEGACY_SHA:
        raise ValueError("Legacy adapter checksum mismatch")
    delta = load_file(str(path), device="cpu")
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32,
                                             target_modules=["q_proj", "v_proj"], lora_dropout=0))
    with torch.no_grad():
        for i, layer in enumerate(model.get_base_model().model.layers):
            for j, proj in enumerate((layer.self_attn.q_proj, layer.self_attn.v_proj)):
                index = 2 * i + j
                for letter, target in (("a", proj.lora_A.default.weight), ("b", proj.lora_B.default.weight)):
                    weight = delta.pop(f"{index}.{letter}")
                    if target.shape != weight.shape:
                        raise ValueError(f"Legacy LoRA shape differs at layer {i}")
                    target.copy_(weight)
    if delta:
        raise ValueError("Unconsumed legacy LoRA weights")
    return model.eval()


def scorer(base, adapter, *, unmerged=False):
    model = train.lora.load_base(base)
    if adapter and (adapter / "adapter.safetensors").exists():
        model = legacy_adapter(model, adapter)
    elif adapter:
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
        if not unmerged:
            model = model.merge_and_unload(safe_merge=True)
    model.eval()
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False, padding_side="left")
    no, yes = tok.convert_tokens_to_ids(["no", "yes"])

    @torch.inference_mode()
    def read(q, docs, reading="strict"):
        if not docs:
            return []
        prompt = [train.judge_prompt(q, d, reading) for d in docs]
        batch = tok(prompt, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
        logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        return (logits[:, yes] - logits[:, no]).tolist()

    return read


def metrics(rows, full):
    ans = [r for r in rows if r["targets"]]
    empty = [r for r in rows if not r["targets"]]
    wrong = [set(full[r["key"]]) - set(r["targets"]) for r in ans]
    result = dict(
        rows=len(rows),
        answerable=len(ans),
        targets=sum(len(r["targets"]) for r in ans),
        hit5=sum(bool(set(full[r["key"]][:5]) & set(r["targets"])) for r in ans),
        wrong_full_answerable=sum(map(len, wrong)),
        nontarget_full=sum(map(len, wrong)) + sum(len(full[r["key"]]) for r in empty),
        noise_rows=sum(bool(full[r["key"]]) for r in empty),
        targets_in_full=sum(len(set(full[r["key"]]) & set(r["targets"])) for r in ans),
    )
    if rows[0]["group"] == "tasks":
        result["confused_rows"] = sum(bool(set(full[r["key"]][:5]) - set(r["targets"]) - set(r["ok"])) for r in ans)
        result["unrelated_full"] = sum(len(w - set(r["ok"])) for r, w in zip(ans, wrong))
    return result


def measurement(read, rows):
    rng = np.random.default_rng(0)
    eligible = [r for r in rows if r["group"] == "test" and len(r["docs"]) == 10]
    sample = [eligible[i] for i in rng.choice(len(eligible), 35, replace=False)]
    stats = {}
    for mode in ("10_strict", "6_strict_4_generic"):
        times = []
        for row in sample:
            docs = [d["doc"] for d in row["docs"]]
            torch.cuda.synchronize()
            start = time.perf_counter()
            if mode == "10_strict":
                read(row["q"], docs)
            else:
                read(row["q"], docs[:6])
                read(row["q"], docs[6:], "generic")
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
        stats[mode] = {
            "unit": "ms/round",
            "n": 30,
            "warmups": 5,
            "p50": float(np.percentile(times[5:], 50)),
            "p95": float(np.percentile(times[5:], 95)),
        }
    return stats


def evaluate(base, adapter, rows, *, unmerged=False, pair_scores=None, timed=True, details=None):
    read = scorer(base, adapter, unmerged=unmerged)
    torch.cuda.reset_peak_memory_stats()
    timing = measurement(read, rows) if timed else {}
    full = {}
    for row in rows:
        docs = row["docs"]
        gaps = read(row["q"], [d["doc"] for d in docs])
        if not np.isfinite(gaps).all():
            raise ValueError(f"Non-finite judge score: {row['key']}")
        if pair_scores is not None and row["group"] in PARITY_FIELDS:
            pair_scores[row["key"]] = gaps
        facts = [
            dict(fact_id=d["key"], cos=d["cos"], rank=d["rank"], strict=s) for d, s in zip(docs, gaps, strict=True)
        ]
        words = {d["key"] for d in docs if d["words"]}
        allowed = {d["key"] for d in docs if d["addable"]}
        shown, pointers = rule.decide(facts, row["base"], words, row["ask"], 0.55, 7, allowed.__contains__)
        full[row["key"]] = shown
        if details is not None:
            details[row["key"]] = {"full": shown, "pointers": pointers}
    result = {g: metrics([r for r in rows if r["group"] == g], full) for g in ("test", "tasks", "dev")}
    tasks_without_t12 = [r for r in rows if r["group"] == "tasks" and r["key"] != "task:T12"]
    if len(tasks_without_t12) != 35:
        raise ValueError("Expected 35 J-T rows after omitting T12")
    result["tasks_without_t12"] = metrics(tasks_without_t12, full)
    result.update(
        timing=timing,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
    )
    del read
    gc.collect()
    torch.cuda.empty_cache()
    return result


def parity(base, legacy, merged, rows, output):
    check_base(base)
    if file_sha(merged / "model.safetensors") != MERGED_SHA:
        raise ValueError("Section 5.2 requires the reference CPU-merged checkpoint")
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        if file_sha(base / name) != file_sha(merged / name):
            raise ValueError(f"Merged reference has a different {name}")
    before, after = {}, {}
    a = evaluate(merged, None, rows, pair_scores=before, timed=False)
    b = evaluate(base, legacy, rows, pair_scores=after, timed=False)
    diff = {}
    for group in PARITY_FIELDS:
        ds = [abs(x - y) for r in rows if r["group"] == group
              for x, y in zip(before[r["key"]], after[r["key"]], strict=True)]
        diff[group] = dict(pairs=len(ds), max_abs=max(ds))
    ok = all(a[g][k] == b[g][k] for g, fields in PARITY_FIELDS.items() for k in fields)
    report = dict(merged={g: a[g] for g in PARITY_FIELDS}, unmerged={g: b[g] for g in PARITY_FIELDS},
                  logit_difference=diff, max_abs=max(v["max_abs"] for v in diff.values()), reading="strict",
                  base_sha256=BASE_SHA, adapter_sha256=LEGACY_SHA, merged_sha256=MERGED_SHA,
                  versions=train.versions(), device=torch.cuda.get_device_name(), passed=ok)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report, indent=2), flush=True)
    if not ok:
        raise SystemExit("Section 5.2 metrics differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--recall-race", type=Path, default=ROOT.parent / "hermes-optimization/memory/recall-race")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--parity-report", type=Path, help="Run only section 5.2, write a new report and exit.")
    args = parser.parse_args()
    rows, reference = cases(args.recall_race)
    baseline = args.baseline or args.recall_race.parents[1] / "vendor/models/qwen3-reranker-0.6b-ft"
    if args.parity_report:
        return parity(args.base, args.adapter, baseline, rows, args.parity_report)
    meta_file = args.adapter / "manifest.json"
    v4 = meta_file.is_file() and load(meta_file).get("recipe") == "v4"
    legacy = ROOT / "models/recall-lora"
    if v4:
        check_base(args.base)
    arms = {"student": evaluate(args.base, args.adapter, rows, unmerged=v4),
            "0.6B-recall-lora": evaluate(args.base, legacy, rows) if v4 else evaluate(baseline, None, rows)}
    results = args.adapter / "results"
    results.mkdir(exist_ok=True)
    for code, group in (("J-H", "test"), ("J-T", "tasks"), ("J-dev", "dev")):
        report = {
            name: {
                "metrics": arm[group],
                "latency": arm["timing"],
                "peak_allocated_mib": arm["peak_allocated_mib"],
                "peak_reserved_mib": arm["peak_reserved_mib"],
            }
            for name, arm in arms.items()
        }
        report.update(
            test=code,
            device=torch.cuda.get_device_name(),
            versions=train.versions(),
            run=args.adapter.name,
            archived_decision_model=reference[group],
            judge="N=10; frozen judged_recall.decide; full text",
            rule_sha256=hashlib.sha256(Path(rule.__file__).read_bytes()).hexdigest(),
        )
        if v4:
            if code == "J-T":
                for name, arm in arms.items():
                    report[name]["without_T12"] = arm["tasks_without_t12"]
            archived = load(next((MIXED / "results").glob(f"{code}-20261209-033130.json")))
            report[MIXED.name] = {"metrics": archived["student"]["metrics"], "source_run": MIXED.name}
        with (results / f"{code}-{datetime.now():%Y%m%d-%H%M%S}.json").open("x", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(code, {name: arm[group] for name, arm in arms.items()}, flush=True)


if __name__ == "__main__":
    main()
