"""A reminder adapter on the Instinct 2B base (PLAN.md): does a whole message hold something to keep?
    python fit_remind.py build                          here, no torch: work/data.json, every prompt written out
    python fit_remind.py run <data.json> <base> <out>   the 3080, needs only this file and data.json; a job that is done is skipped
    python fit_remind.py probe <data.json> <base>       12 steps of the larger recipe: speed and peak memory, then scores and a save, nothing left behind
    python fit_remind.py report <out>                   here: held-out hits and false reminders, no text
    python fit_remind.py selftest"""
import collections, hashlib, json, math, os, random, sys, time
from pathlib import Path
WORDS, WEIGHTS = [2083, 9405], "9d1a9edc371dd1dd1b067c1302c99122b70132cb1e7d7db029047508c8028a26"  # no, yes; the pinned checkpoint
FOLDS, EPOCHS, RATE, BATCH, TOKENS, OLD = 5, 3, 2e-4, 16, 1280, 600  # OLD: old sentences drawn from each label
RECIPES = ("new", "mixed"); JOBS = [(r, f) for r in RECIPES for f in (*range(FOLDS), "all")]
INSTRUCT = ("Does the user's message state, anywhere in it, a preference, a rule, a decision, a correction, a fact about the user, "
            "their people, places, devices or projects, or something put off for later, that their assistant should remember in later "
            "sessions? A question, a request about the one thing at hand, a passing state, or an instruction about this reply alone does not qualify.")
QUERY = "Does the message in the document contain something the user would want remembered in a later session?"
def require(ok, why):
    if not ok: raise SystemExit("STOP: " + why)
def fold(group): return int(hashlib.sha256(group.encode()).hexdigest(), 16) % FOLDS


def build():
    import ast
    here = Path(__file__).resolve().parent; root = here.parents[2]; keeping = root / "training/keeping"; new = keeping / "messages-20261222"
    lines = lambda p: [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    source = ast.parse((root / "src/agents_memory_ledger/engine/semantic/managed_server.py").read_text(encoding="utf-8"))
    shell = {n.targets[0].id: ast.literal_eval(n.value) for n in source.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("_JUDGE_HEAD", "_JUDGE_TAIL")}
    prompt = lambda text: f"{shell['_JUDGE_HEAD']}<Instruct>: {INSTRUCT}\n<Query>: {QUERY}\n<Document>: {text}{shell['_JUDGE_TAIL']}"
    decided = json.loads((new / "decisions.json").read_text(encoding="utf-8")); rows = []
    for r in lines(new / "messages.jsonl"):
        for cell in ("keep_short", "plain_short", "keep_long", "plain_long"):
            if decided[f"{r['id']}/{cell}"]["kept"]: rows.append(dict(id=f"{r['id']}/{cell}", src="new", group=r["id"], y=int(cell.startswith("keep")), text=r[cell]))
    old = {}
    for name in ("sentences.jsonl", "corrections.jsonl", "paired-20261209.jsonl", "supplement-20261209-gpt.jsonl", "supplement-20261209-qwen.jsonl"):
        for r in lines(keeping / name): old.setdefault(r["text"], int(r["label"] == "keep"))
    rng = random.Random(20261223)
    for y in (0, 1): rows += [dict(id=f"old-{y}-{n}", src="old", group="", y=y, text=t) for n, t in enumerate(rng.sample(sorted(t for t, v in old.items() if v == y), OLD))]
    for name in ("keeping-holdout.txt", "keeping-holdout-2026-12-07.txt", "keeping-statements.txt"):  # other writers; scored, never trained on
        for y, side in zip((1, 0), (root / "benchmarks" / name).read_text(encoding="utf-8").split("\n[keep]\n")[1].split("\n[plain]\n")):
            rows += [dict(id=f"{name}/{y}/{n}", src="other", group="", y=y, text=t.strip()) for n, t in enumerate(t for t in side.split("\n\n") if t.strip())]
    seen = collections.Counter(r["text"] for r in rows if r["src"] != "other"); require(not any(r["text"] in seen for r in rows if r["src"] == "other"), "a held-out message is in the training rows")
    data = json.dumps([dict(id=r["id"], src=r["src"], group=r["group"], y=r["y"], prompt=prompt(r["text"])) for r in rows], ensure_ascii=False).encode()
    (here / "work").mkdir(exist_ok=True); (here / "work/data.json").write_bytes(data)
    print(collections.Counter((r["src"], r["y"]) for r in rows), "folds", collections.Counter(fold(r["group"]) for r in rows if r["src"] == "new"), "sha256", hashlib.sha256(data).hexdigest())


def split(rows, recipe, held):
    """What a job trains on and what it is then asked: its own fold, or the other writers' messages for the adapter on all."""
    train = [r for r in rows if r["src"] == "new" and (held == "all" or fold(r["group"]) != held)] + [r for r in rows if r["src"] == "old" and recipe == "mixed"]
    return train, [r for r in rows if (r["src"] == "other" if held == "all" else r["src"] == "new" and fold(r["group"]) == held)]


def micro(rows, batch):
    """Neighbours in length together, at most TOKENS with the padding."""
    out = []
    for i in sorted(batch, key=lambda i: -len(rows[i]["ids"])):
        if out and (len(out[-1]) + 1) * len(rows[out[-1][0]]["ids"]) <= TOKENS: out[-1].append(i)
        else: out.append([i])
    return out


def load(data, base):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = Path(base); weights = list(base.glob("*.safetensors")); require(len(weights) == 1, "one weights file wanted")
    with weights[0].open("rb") as f: require(hashlib.file_digest(f, "sha256").hexdigest() == WEIGHTS, "not the pinned base")
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False); require([tok.encode(w, add_special_tokens=False) for w in ("no", "yes")] == [[w] for w in WORDS], "other words")
    rows = json.loads(Path(data).read_bytes())
    for r, ids in zip(rows, tok([r["prompt"] for r in rows], add_special_tokens=False, truncation=False)["input_ids"], strict=True): r["ids"] = ids
    print("longest prompt", max(len(r["ids"]) for r in rows), "tokens", flush=True); require(max(len(r["ids"]) for r in rows) <= TOKENS, "a prompt over the limit")
    net, info = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, use_safetensors=True, output_loading_info=True, use_kernels=False, local_files_only=True, trust_remote_code=False)
    require(not any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")) and len(net.model.layers) == 24, "weights did not load whole")
    torch.cuda.set_per_process_memory_fraction(.85)  # out of memory rather than into the slow shared memory
    net.requires_grad_(False).cuda()  # no gradient checkpointing: the prompts are short and it costs time
    return net, tok.pad_token_id, rows


def attach(net):
    """Rank 16, alpha 16 on the MLP of all 24 layers: what instinct.py serves, under the names it reads."""
    import torch
    from torch.nn import functional as F
    class Adapter(torch.nn.Module):
        def __init__(self, base):
            super().__init__(); self.base = base
            self.A, self.B = (torch.nn.Parameter(torch.zeros(s, device=base.weight.device, dtype=torch.float32)) for s in ((16, base.in_features), (base.out_features, 16)))
        def forward(self, x): return self.base(x) + F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype))
    params = {}
    for i, layer in enumerate(net.model.layers):
        for part in ("gate_proj", "up_proj", "down_proj"):
            pair = Adapter(getattr(layer.mlp, part)); setattr(layer.mlp, part, pair)
            for k in "AB": params[f"model.layers.{i}.mlp.{part}.lora_{k}.weight"] = getattr(pair, k)
    require({id(p) for p in params.values()} == {id(p) for p in net.parameters() if p.requires_grad}, "something else would train")
    return params


def logits(net, pad, rows):
    import torch
    w = max(len(r["ids"]) for r in rows); dev = net.device
    x = torch.tensor([[pad] * (w - len(r["ids"])) + r["ids"] for r in rows], device=dev); mask = torch.tensor([[0] * (w - len(r["ids"])) + [1] * len(r["ids"]) for r in rows], device=dev)
    return net(input_ids=x, attention_mask=mask, use_cache=False, logits_to_keep=1).logits[:, -1].float()


def job(net, pad, params, train, asked, save=None, most=None):
    import torch
    torch.manual_seed(0)
    with torch.no_grad():
        for n, p in params.items(): torch.nn.init.kaiming_uniform_(p, a=math.sqrt(5)) if ".lora_A." in n else p.zero_()
    opt = torch.optim.AdamW(params.values(), lr=RATE, weight_decay=0.0); start, steps, out = time.monotonic(), 0, []
    for epoch in range(1, EPOCHS + 1):
        order = list(range(len(train))); random.Random(epoch).shuffle(order); net.train(); total = 0.0
        for at in range(0, len(order), BATCH):
            batch = order[at:at + BATCH]; opt.zero_grad(set_to_none=True)
            for part in micro(train, batch):
                loss = torch.nn.functional.cross_entropy(logits(net, pad, [train[i] for i in part]), torch.tensor([WORDS[train[i]["y"]] for i in part], device=net.device), reduction="sum")
                require(math.isfinite(loss.item()), "loss is not finite"); (loss / len(batch)).backward(); total += loss.item()
            opt.step(); steps += 1
            if steps == most: break
        spent = time.monotonic() - start; net.eval(); scores = {}
        with torch.inference_mode():
            for part in micro(asked, range(len(asked))):
                z = logits(net, pad, [asked[i] for i in part]); scores.update((asked[i]["id"], round(v, 4)) for i, v in zip(part, (z[:, WORDS[1]] - z[:, WORDS[0]]).tolist()))
        out.append(dict(epoch=epoch, loss=round(total / len(order), 4), steps=steps, seconds=round(spent, 1), scores=scores))
        if save: out[-1]["sha256"] = save(epoch)
        print({k: v for k, v in out[-1].items() if k != "scores"}, flush=True)
        if most: break
    return out


def run(data, base, out):
    from safetensors.torch import save_file
    out = Path(out); out.mkdir(parents=True, exist_ok=True); net, pad, rows = load(data, base); params = attach(net)
    for recipe, held in JOBS:
        done = out / f"{recipe}-{held}.json"
        if done.exists(): print("done before:", done.name, flush=True); continue
        def save(epoch):
            path = out / f"{recipe}-e{epoch}.safetensors"; save_file({n: p.detach().cpu().contiguous() for n, p in params.items()}, str(path)); return hashlib.sha256(path.read_bytes()).hexdigest()
        train, asked = split(rows, recipe, held); print(f"{recipe} {held}: {len(train)} to train on, {len(asked)} asked", flush=True)
        got = dict(recipe=recipe, held=held, trained=len(train), data=hashlib.sha256(Path(data).read_bytes()).hexdigest(), script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), epochs=job(net, pad, params, train, asked, save if held == "all" else None))
        part = done.with_suffix(".part"); part.write_text(json.dumps(got), encoding="utf-8"); part.replace(done)  # whole or not at all: the power may go
    print("finished", flush=True)


def probe(data, base):
    import tempfile, torch
    from safetensors.torch import load_file, save_file
    net, pad, rows = load(data, base); params = attach(net); train, asked = split(rows, "mixed", 0); path = Path(tempfile.gettempdir()) / "remind-probe.safetensors"
    def save(epoch): save_file({n: p.detach().cpu().contiguous() for n, p in params.items()}, str(path)); return "probe"
    told = job(net, pad, params, train, asked[:40], save, most=12)[0]; back = load_file(str(path)); path.unlink()
    require(len(told["scores"]) == 40 and len(back) == 144 and all(back[n].equal(p.detach().cpu()) for n, p in params.items()), "scores or weights did not come back whole")
    todo = sum(math.ceil(len(split(rows, r, h)[0]) / BATCH) * EPOCHS for r, h in JOBS)
    print("weights and scores ok, peak MiB", torch.cuda.max_memory_reserved() >> 20, f"| all {todo} steps: about {todo * told['seconds'] / told['steps'] / 60:.0f} minutes")


def bar(scores, truth, most):
    """The lowest score to remind from with at most *most* false reminders, and the hits it leaves."""
    plain = sorted((s for i, s in scores.items() if not truth[i]), reverse=True); at = plain[most] if most < len(plain) else -math.inf
    return at, sum(s > at for i, s in scores.items() if truth[i]), sum(s > at for s in plain)


def report(out):
    rows = {r["id"]: r for r in json.loads((Path(__file__).resolve().parent / "work/data.json").read_bytes())}; truth = {i: r["y"] for i, r in rows.items()}
    for recipe in RECIPES:
        folds = [json.loads((Path(out) / f"{recipe}-{f}.json").read_text(encoding="utf-8")) for f in range(FOLDS)]; final = json.loads((Path(out) / f"{recipe}-all.json").read_text(encoding="utf-8"))
        for e in range(EPOCHS):
            held = {i: s for f in folds for i, s in f["epochs"][e]["scores"].items()}; require(held.keys() == {i for i, r in rows.items() if r["src"] == "new"}, "not every message was held out once")
            told = []
            for share in (.01, .02, .03):
                at, hits, false = bar(held, truth, int(share * sum(not truth[i] for i in held))); other = final["epochs"][e]["scores"]
                told.append(f"{share:.0%}: from {at:.2f} hits {hits}/{sum(truth[i] for i in held)} false {false} | other writers {sum(s > at for i, s in other.items() if truth[i])}/{sum(truth[i] for i in other)} false {sum(s > at for i, s in other.items() if not truth[i])}")
            print(recipe, "epoch", e + 1, "loss", final["epochs"][e]["loss"], *told, sep="\n   ")


def selftest():
    rows = [dict(id=f"g{g}/{y}", src="new", group=f"g{g}", y=y) for g in range(50) for y in (0, 1)] + [dict(id=f"o{n}", src="old", group="", y=n % 2) for n in range(9)] + [dict(id="k", src="other", group="", y=1)]
    held = []
    for f in range(FOLDS):
        train, asked = split(rows, "new", f); held += [r["id"] for r in asked]; assert not {r["group"] for r in train} & {r["group"] for r in asked} and len(train) + len(asked) == 100
        assert len(split(rows, "mixed", f)[0]) == len(train) + 9
    assert sorted(held) == sorted(r["id"] for r in rows if r["src"] == "new") and [r["id"] for r in split(rows, "mixed", "all")[1]] == ["k"] and len(split(rows, "mixed", "all")[0]) == 109
    assert bar(dict(a=3, b=2, c=1, d=0), dict(a=1, b=0, c=1, d=0), 0) == (2, 1, 0) and bar(dict(a=3, b=2, c=1, d=0), dict(a=1, b=0, c=1, d=0), 1) == (0, 2, 1)
    lens = [dict(ids=[0] * n) for n in (TOKENS, TOKENS // 2, TOKENS // 2, 10, 10)]; assert sorted(i for p in micro(lens, range(5)) for i in p) == list(range(5)) and all(len(p) * len(lens[p[0]]["ids"]) <= TOKENS for p in micro(lens, range(5)))
    print("selftest ok")


if __name__ == "__main__": dict(build=build, run=run, probe=probe, report=report, selftest=selftest)[sys.argv[1]](*sys.argv[2:])
