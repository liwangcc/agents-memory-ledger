"""WSL, the 4060. T1 of PLAN.md: the shipped 24-layer adapter trained on, with work/train.jsonl and pairs it
learnt from. An old question comes with as many facts to give as not to: drawn at random, its source alone told the label.
    fit_push.py check          tokenizer only: counts, lengths, and the shortcut gauge on the whole mix
    fit_push.py fit <name> [n] two epochs into work/<name>/e<k>/instinct.safetensors; n: stop after n steps, to time it"""
import hashlib, json, math, os, random, sys, tempfile, time
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[2]
sys.path[:0] = [str(ROOT / "results/recall-depth-20261215"), str(ROOT / "src"), str(ROOT / "src/agents_memory_ledger/engine/semantic"), str(ROOT / "training/recall")]
os.environ.update(SEMANTIC_DB=str(Path(tempfile.gettempdir()) / "none.db"), SEMANTIC_STORE_ID="x", SEMANTIC_CACHE=tempfile.gettempdir(), SEMANTIC_LOG="", SEMANTIC_WIDE_HS="")
import managed_server as server  # the product's own prompt
BASE = Path(os.environ["AML_BENCH_INSTINCT"]); WORDS = [2083, 9405]  # no, yes
SHIPPED = ROOT / "models/instinct-2b/adapter-24l-e2.safetensors"; RATE, EPOCHS, BATCH, TOKENS = 5e-5, 2, 16, 4096
def require(ok, why):
    if not ok: raise SystemExit("STOP: " + why)
def file_sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prompt(q, doc): return server.pair_prefix(server._JUDGE_HEAD, server._JUDGE_READINGS["strict"], q) + server.judge_doc(doc, "") + server._JUDGE_TAIL
def data():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True, trust_remote_code=False); require([tok.encode(w, add_special_tokens=False) for w in ("no", "yes")] == [[w] for w in WORDS], "other words"); new = [json.loads(l) for l in (H / "work/train.jsonl").read_text(encoding="utf-8").splitlines()]
    encoded = tok([prompt(r["q"], r["doc"]) for r in new], add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    rows = [dict(ids=i, y=r["y"], group=r["group"], new=True, q=r["q"], doc=r["doc"]) for i, r in zip(encoded, new, strict=True)]
    old = [r for r in json.loads((ROOT / "training/runs/long-20261221/work/train_encoded.json").read_bytes())["old_train"] if not r["key"].startswith("new-20261218/")]; require(len(old) == 29265, "not the pairs of the shipped adapter")
    head, mid = prompt("\0", "\1").split("\0"); mid, tail = mid.split("\1"); asked = {}
    for r, text in zip(old, tok.batch_decode([r["ids"] for r in old], skip_special_tokens=False, clean_up_tokenization_spaces=False)):
        require(text.startswith(head) and text.endswith(tail) and mid in text, "an old prompt with another frame"); q, doc = text[len(head):-len(tail)].split(mid, 1)
        asked.setdefault((r["key"].split("/")[0], q), ([], []))[r["target"]].append(dict(ids=r["ids"], y=r["target"], group=f"old/{q}", new=False, q=q, doc=doc))
    rng = random.Random(20261222)
    for no, yes in asked.values():
        n = min(len(no), len(yes)); rows += rng.sample(no, n) + rng.sample(yes, n)
    return tok, rows
def plan(rows, epoch):
    order = list(range(len(rows))); random.Random(epoch).shuffle(order); return [order[i:i + BATCH] for i in range(0, len(order), BATCH)]
def micro(rows, batch):
    """Neighbours in length together, at most TOKENS with the padding."""
    out = []
    for i in sorted(batch, key=lambda i: -len(rows[i]["ids"])):
        if out and (len(out[-1]) + 1) * len(rows[out[-1][0]]["ids"]) <= TOKENS: out[-1].append(i)
        else: out.append([i])
    return out
def check():
    import shortcuts
    _, rows = data(); L = sorted(len(r["ids"]) for r in rows if r["new"]); print(len(rows), "pairs,", sum(r["new"] for r in rows), "new; to give: new", sum(r["y"] for r in rows if r["new"]), "old", sum(r["y"] for r in rows if not r["new"]), "| new tokens median, longest", L[len(L) // 2], L[-1])
    for name, part in (("old part", [r for r in rows if not r["new"]]), ("whole mix", rows)): g = shortcuts.gauge(part); g["fact alone"] = shortcuts.gauge([dict(r, group=r["doc"]) for r in part])["fact alone"]; print(name, {k: (v["auc"], "ok" if v["ok"] else "OUT") for k, v in g.items()})  # a fact is never scored by a model that saw it
def main(name, most=None):
    dest = H / "work" / name; require(not dest.exists(), f"{dest} is there already"); tok, rows = data()
    import torch, prefix
    from fit import Adapter
    from safetensors.torch import load_file, save_file
    torch.cuda.set_per_process_memory_fraction(7000 * 2**20 / torch.cuda.get_device_properties(0).total_memory)
    net = prefix.get_model(BASE, "2b").cuda(); params = {}; shipped = load_file(str(SHIPPED))  # get_model checks the weights' hash
    for i, layer in enumerate(net.model.layers):
        for part in ("gate_proj", "up_proj", "down_proj"):
            pair = Adapter(getattr(layer.mlp, part)); setattr(layer.mlp, part, pair)
            for k in "AB": params[f"model.layers.{i}.mlp.{part}.lora_{k}.weight"] = getattr(pair, k)
    with torch.no_grad():
        for n, p in params.items(): p.copy_(shipped.pop(n))
    require(not shipped and {id(p) for p in params.values()} == {id(p) for p in net.parameters() if p.requires_grad}, "adapter tensors do not match")
    pad = tok.pad_token_id
    net.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False, "preserve_rng_state": False})
    def logits(ids):
        w = max(map(len, ids)); x = torch.tensor([[pad] * (w - len(r)) + r for r in ids], device="cuda"); mask = torch.tensor([[0] * (w - len(r)) + [1] * len(r) for r in ids], device="cuda")
        return net(input_ids=x, attention_mask=mask, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    opt = torch.optim.AdamW(params.values(), lr=RATE, weight_decay=0.0); start = time.monotonic(); steps = 0; log = dict(rate=RATE, epochs=EPOCHS, batch=BATCH, pairs=len(rows), new=sum(r["new"] for r in rows), shipped=file_sha(SHIPPED), train=file_sha(H / "work/train.jsonl"), script=file_sha(Path(__file__)), saved=[])
    for epoch in range(1, EPOCHS + 1):
        net.train(); total = {True: [0.0, 0], False: [0.0, 0]}
        for step, batch in enumerate(plan(rows, epoch), 1):
            opt.zero_grad(set_to_none=True)
            for part in micro(rows, batch):
                each = torch.nn.functional.cross_entropy(logits([rows[i]["ids"] for i in part]), torch.tensor([WORDS[rows[i]["y"]] for i in part], device="cuda"), reduction="none")
                (each.sum() / len(batch)).backward()
                for i, v in zip(part, each.tolist()): require(math.isfinite(v), "loss is not finite"); total[rows[i]["new"]][0] += v; total[rows[i]["new"]][1] += 1
            opt.step(); steps += 1
            if step % 100 == 0 or steps == most: print(f"epoch {epoch} step {step}/{math.ceil(len(rows) / BATCH)}", {("new" if k else "old"): round(s / max(1, n), 4) for k, (s, n) in total.items()}, round(time.monotonic() - start), "s, peak MiB", torch.cuda.max_memory_reserved() >> 20, flush=True)
            if steps == most: return
        path = dest / f"e{epoch}"; path.mkdir(parents=True); save_file({n: p.detach().cpu().contiguous() for n, p in params.items()}, str(path / "instinct.safetensors"))
        log["saved"].append(dict(epoch=epoch, loss={("new" if k else "old"): s / n for k, (s, n) in total.items()}, sha256=file_sha(path / "instinct.safetensors"), seconds=round(time.monotonic() - start))); (dest / "log.json").write_text(json.dumps(log, indent=1)); print("saved", epoch, flush=True)
if __name__ == "__main__": check() if sys.argv[1] == "check" else main(sys.argv[2], int(sys.argv[3]) if sys.argv[3:] else None)
