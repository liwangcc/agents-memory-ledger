"""Score one group on one stage. Loads exactly one model per process and never reads gold."""
import argparse
from datetime import date, datetime, timezone
import hashlib
from importlib.metadata import version
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import torch

from common import (EXTRA, GROUPS, HS, I2B, I2B_LORA, MICROBATCH, OUT, PLAN, Q06, Q06_LORA, ROOT, WARMUP,
                    code_hashes, load, require, rows, save, sha)

LEADING_DATE = re.compile(r"(\d{4})[-/](\d{2})[-/](\d{2})")


def tensors_sha(pairs):
    """One digest for {module: (A, B)}, comparable between a file and what a model holds."""
    digest = hashlib.sha256()
    for name in sorted(pairs):
        digest.update(name.encode())
        for t in pairs[name]:
            digest.update(t.detach().float().cpu().numpy().tobytes())
    return digest.hexdigest()


def adapter_receipt(file_pairs, held_pairs, cast):
    """Prove the tensors in the model are the frozen file's, and say which layers they cover."""
    loaded, expected = tensors_sha(held_pairs), tensors_sha({k: tuple(map(cast, v)) for k, v in file_pairs.items()})
    require(loaded == expected and len(held_pairs) == len(file_pairs), "adapter tensors differ from the file")
    layers = sorted({int(k.split(".")[2]) for k in held_pairs})
    return dict(loaded_tensors_sha256=loaded, modules=len(held_pairs), layers=[layers[0], layers[-1], len(layers)],
                projections=sorted({k.rsplit(".", 1)[1] for k in held_pairs}),
                parameters=sum(t.numel() for v in held_pairs.values() for t in v),
                min_b_norm=min(float(v[1].float().norm()) for v in held_pairs.values()))


def dated(doc):
    """Hindsight's date prefix (engine/search/reranking.py), from the body's own leading date."""
    m = LEADING_DATE.match(doc)
    if not m:
        return doc
    day = date(*map(int, m.groups()))
    return f"[Date: {day.strftime('%B %d, %Y')} ({day.isoformat()})] {doc}"


def hindsight(prefix):
    """hindsight_api 1.3.2 LocalSTCrossEncoder: raw logits, FP32, the model's own token limit."""
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(str(HS), device="cuda", model_kwargs={"low_cpu_mem_usage": False},
                         activation_fn=torch.nn.Identity())
    wrap = dated if prefix else (lambda d: d)

    def score(q, docs):
        return model.predict([(q, wrap(d)) for d in docs], batch_size=MICROBATCH, show_progress_bar=False).tolist()

    def lengths(q, docs):
        return [len(x) for x in model.tokenizer([q] * len(docs), [wrap(d) for d in docs],
                                                truncation=False)["input_ids"]]

    weights = next(model.model.parameters())
    receipt = dict(weights_sha256=sha(HS / "model.safetensors"), dtype=str(weights.dtype), limit=model.max_length,
                   device=str(weights.device), date_prefix=prefix)
    return score, lengths, receipt, None


def ledger(group):
    """The sidecar's own kernels. The two 2B groups differ in one line: whether the LoRA is attached."""
    small = group == "q06-lora"
    work = tempfile.mkdtemp(prefix="rerank-cross-")
    os.environ.update(SEMANTIC_DB=str(Path(work) / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                      SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="standard" if small else "instinct-2b-bf16",
                      SEMANTIC_JUDGE_MODEL=str(Q06 if small else I2B),
                      SEMANTIC_JUDGE_ADAPTER=str(Q06_LORA) if small else "",
                      SEMANTIC_KEEP_ADAPTER="", SEMANTIC_KEEP_MODEL="")
    sys.path.insert(0, str(ROOT / "src/agents_memory_ledger/engine/semantic"))
    import managed_server as server
    from safetensors.torch import load_file
    switch = None
    if small:
        import shared_base
        server.load_judge()
        held = server.STATE["adapters"]
        require(server.STATE["judge"] is not None and held is not None and held.active == "judge", "0.6B load failed")
        model = server.STATE["judge"][1]
        names = {m: n for n, m in model.named_modules()}
        scale, file_pairs = shared_base.read(Q06_LORA)
        require(all(v["judge"][2] == scale == 1.0 for v in held._held.values()), "unexpected LoRA scale")
        receipt = adapter_receipt(file_pairs, {names[m]: v["judge"][:2] for m, v in held._held.items()}, lambda t: t)
        receipt.update(base_sha256=sha(Q06 / "model.safetensors"), scale=scale,
                       adapter_sha256=sha(Q06_LORA / "adapter_model.safetensors"))
        switch = held.use
    else:
        import instinct
        require(all(sha(I2B / k) == v for k, v in instinct._FILES.items()), "wrong Instinct 2B base")
        model, tok = instinct._load(I2B)
        receipt = dict(base_sha256=instinct._FILES["model.safetensors-00001-of-00001.safetensors"], adapter=None)
        if group == "i2b-lora":
            weights = load_file(I2B_LORA)
            file_pairs = {k[:-len(".lora_A.weight")]: (weights[k], weights[k.replace("lora_A", "lora_B")])
                          for k in weights if k.endswith(".lora_A.weight")}
            instinct._attach(model, weights, 24)
            held = {n: (m.a, m.b) for n, m in model.named_modules() if isinstance(m, instinct.Adapted)}
            receipt.update(adapter_receipt(file_pairs, held, lambda t: t.bfloat16()), adapter_sha256=sha(I2B_LORA))
        require(sum(isinstance(m, instinct.Adapted) for m in model.modules()) == (72 if group == "i2b-lora" else 0),
                "unexpected LoRA coverage")
        server.STATE["judge"] = instinct._compact(model, tok, [2083, 9405])
        server.STATE["window"] = instinct.BATCH["instinct-2b-bf16"]
    tok, model = server.STATE["judge"][:2]
    receipt.update(dtype=str(next(model.parameters()).dtype), limit=None, window=server.STATE["window"],
                   prompt_sha256=hashlib.sha256((server._JUDGE_HEAD + server._JUDGE_READINGS["strict"]
                                                 + server._JUDGE_TAIL).encode()).hexdigest())

    def score(q, docs):
        return server.judge_scores(q, docs)["strict"]

    def lengths(q, docs):
        prefix = server.pair_prefix(server._JUDGE_HEAD, server._JUDGE_READINGS["strict"], q)
        return [len(x) for x in tok([prefix + d + server._JUDGE_TAIL for d in docs],
                                    add_special_tokens=False)["input_ids"]]

    return score, lengths, receipt, switch


def timed(score, row):
    docs = [d for _, d in row["docs"]]
    torch.cuda.synchronize()
    start = time.perf_counter()
    values = [v for pos in range(0, len(docs), MICROBATCH) for v in score(row["q"], docs[pos:pos + MICROBATCH])]
    torch.cuda.synchronize()
    require(len(values) == len(docs) and all(math.isfinite(v) for v in values), "score failure")
    return values, time.perf_counter() - start


def main(group, stage):
    dest = OUT / "scores" / stage / f"{group}.json"
    require(not dest.exists(), f"{dest} exists")
    plan = load(PLAN)
    require(plan["code_sha256"] == code_hashes(), "code changed since the lock. Record it with lock.py --amend.")
    data = rows(stage)
    require(torch.cuda.get_device_name() == "NVIDIA GeForce RTX 4060 Laptop GPU", "wrong device")
    free = torch.cuda.mem_get_info()[0] / 2**20
    torch.cuda.reset_peak_memory_stats()
    score, lengths, receipt, switch = hindsight(group == "hs-date") if group.startswith("hs") else ledger(group)
    torch.cuda.synchronize()
    out = dict(group=group, stage=stage, status="partial", error=None, utc=datetime.now(timezone.utc).isoformat(),
               plan_sha256=sha(PLAN), code_sha256=plan["code_sha256"], model=receipt, microbatch=MICROBATCH,
               warmup=WARMUP, scores={}, seconds={}, tokens={},
               device=dict(name=torch.cuda.get_device_name(), free_before_mib=free,
                           loaded_mib=torch.cuda.memory_allocated() / 2**20),
               versions={p: version(p) for p in ("torch", "transformers", "sentence-transformers", "tokenizers")})
    try:
        for suite, batch in data.items():
            limit = receipt["limit"] or math.inf
            sizes = [n for r in batch for n in lengths(r["q"], [d for _, d in r["docs"]])]
            out["tokens"][suite] = dict(pairs=len(sizes), max=max(sizes), over_512=sum(n > 512 for n in sizes),
                                        truncated=sum(n > limit for n in sizes))
            for r in batch[:WARMUP]:
                timed(score, r)
            out["scores"][suite], out["seconds"][suite] = {}, {}
            for i, r in enumerate(batch, 1):
                out["scores"][suite][r["qid"]], out["seconds"][suite][r["qid"]] = timed(score, r)
                if i % 400 == 0:
                    print(group, stage, suite, i, "/", len(batch), flush=True)
            if stage == "pilot":  # determinism, and that the small base's adapter is really in use
                out.setdefault("repeat", {})[suite] = {r["qid"]: timed(score, r)[0] for r in batch}
                if switch:
                    switch(None)
                    out.setdefault("adapter_off", {})[suite] = {r["qid"]: timed(score, r)[0] for r in batch}
                    switch("judge")
        out["status"] = "complete"
    except BaseException as exc:  # keep what was finished, with the reason
        out["error"] = f"{type(exc).__name__}: {exc}"[:500]
        raise
    finally:
        out["device"].update(peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                             peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                             free_after_mib=torch.cuda.mem_get_info()[0] / 2**20)
        save(dest, out)
        done = {s: len(v) for s, v in out["scores"].items()}
        print(out["status"].upper(), group, stage, done, {s: t["truncated"] for s, t in out["tokens"].items()},
              "peak reserved MiB", round(out["device"]["peak_reserved_mib"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS + EXTRA)
    parser.add_argument("stage", choices=["pilot", "fixed", "wide"])
    args = parser.parse_args()
    main(args.group, args.stage)
