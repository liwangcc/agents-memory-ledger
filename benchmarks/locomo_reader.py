"""Shared offline reader. Run after locomo_local.py, with data and Qwen model paths."""
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

from locomo_local import prepare


def score(answer, gold):
    def words(value):
        return Counter(re.findall(r"\w+", str(value).lower()))
    a, b = words(answer), words(gold)
    return 2 * (a & b).total() / max(1, a.total() + b.total())


def evaluate(data, model_dir, index="0", *modes):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sample = json.loads(Path(data).read_bytes())[int(index)]
    facts = {f["id"]: f["content"] for f in prepare(sample)["facts"]}
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                                                torch_dtype=torch.float16).eval().cuda()
    for mode in modes or ("none", "bge", "holo", "ledger"):
        prefix = f"results/locomo-dated-{index}-"
        source = Path(prefix + ("ledger" if mode == "none" else mode) + ".json")
        rows = json.loads(source.read_bytes())["rows"]
        prompts = []
        for i, row in enumerate(rows):
            assert int(row["qid"]) == i
            if mode == "none":
                row.update(shown=[], pointers=[], tail=[], ms=0)
            ctx = "\n".join(facts[k] for k in row["shown"])
            row["tokens"] = len(tok.encode(ctx, add_special_tokens=False))
            msg = "Use only the notes. Give a short answer with no explanation. If unsupported, reply UNKNOWN."
            q = sample["qa"][i]["question"]
            prompts.append(tok.apply_chat_template([dict(role="system", content=msg),
                                                   dict(role="user", content=f"Notes:\n{ctx}\nQuestion: {q}")],
                                                  tokenize=False, add_generation_prompt=True))
        for start in range(0, len(rows), 8):
            batch = tok(prompts[start:start+8], padding=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                pred = model.generate(**batch, max_new_tokens=32, do_sample=False, top_p=1., temperature=1.,
                                      top_k=0, pad_token_id=tok.pad_token_id)
            for i, text in enumerate(tok.batch_decode(pred[:, batch.input_ids.size(1):],
                                                      skip_special_tokens=True), start):
                row = rows[i]
                row["answer"] = text.strip()
                row["abstain"] = text.strip().upper().rstrip(".!") == "UNKNOWN"
                if row["category"] != 5:
                    row["f1"] = score(text, sample["qa"][i]["answer"])
        Path(prefix + mode + "-qa.json").write_text(json.dumps(rows, indent=1), encoding="utf8")
        summarize(mode, rows)


def summarize(mode, rows):
    adv = [r for r in rows if r["category"] == 5]
    print(mode, "ms", median(r["ms"] for r in rows), "tokens", mean(r["tokens"] for r in rows),
          "adv returned", sum(bool(r["shown"]) for r in adv), "adv answered", sum(not r["abstain"] for r in adv))
    for c in (0, 1, 2, 3, 4):
        group = [r for r in rows if r["category"] != 5 and (not c or r["category"] == c)]
        valid = [r for r in group if r["gold"]]
        print(c, len(valid), sum(bool(set(r["gold"]) & set(r["shown"])) for r in valid),
              sum(set(r["gold"]) <= set(r["shown"]) for r in valid),
              "F1", round(100 * mean(r["f1"] for r in group), 2), flush=True)


if __name__ == "__main__":
    evaluate(*sys.argv[1:])
