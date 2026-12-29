"""The shipped 24-layer adapter trained on with the pairs of mix_hard.py, whole questions at a time. A Linux Python with torch and transformers.
    python fit_hard.py <mix.jsonl> <src dir> <instinct-2b dir> <adapter-24l-e2.safetensors> <out dir> [--attn] [--epochs 2] [--rate 5e-5] [--fresh-rate 2e-4]
        [--group .25] [--kl .25] [--hold 0] [--hold-new] [--kl-to base] [--warmup 0] [--whole-vocabulary] [--longest 512] [--tokens 6144] [--pairs 16] [--steps 0]
        [--probe probe.jsonl] [--no-checkpointing] [--cut] [--try-size]

What is learnt (as runs/long-20261221/fit_long.py, arm L2, but for the first): cross entropy between no and yes, the two the product reads; over the whole vocabulary, as the
fits before, with --whole-vocabulary (it makes no odds for how far the readings drift). .25 times a listwise term over each question
that has facts of both kinds; .25 times the divergence from what the bare 2B says of the same facts, for the questions whose best fact the bare 2B has right ("base" of
a row). --hold: the squared distance to the shipped adapter's own reading ("was" of a row, both held to -10 .. 10) on the old pairs it reads rightly, so that the zero of
the readings stays where the product's limits expect it. --kl-to was: the divergence is from the shipped adapter's word instead. --warmup: steps in which the rate grows
to its own. --hold-new: the new pairs it reads rightly are held as well, so that only what it gets wrong is free to move.
--attn: besides the MLPs' three projections in all 24 layers, those of attention (q, k, v, o) in the layers that have full attention; these start from nothing, at --fresh-rate.
A row whose "y" is null has no label: its reading is held to the shipped adapter's, and nothing else is asked of it (hold_only.py), so that what is not taught stays where it was.
A question's facts stay in one pass; one with more than --pairs of them is cut so that each part has both kinds. Pairs longer than --longest are left out, and said so.
After each epoch <out dir>/e<k>.safetensors and a line in log.json; --probe: pairs that are only read, before and after, with "was": how far the readings have moved.
--cut: a question longer than --tokens is cut to what a pass holds; without it such a question is a pass of its own, however large.
--try-size: forward and back with the largest pass this fit would have, the peak printed, and nothing else; exit code 3 where the card has no room for it."""
import argparse, hashlib, json, math, os, random, sys, tempfile, time
from collections import Counter, defaultdict
from pathlib import Path

WORDS = [2083, 9405]  # no, yes
WEIGHTS, SHIPPED = "9d1a9edc371dd1dd1b067c1302c99122b70132cb1e7d7db029047508c8028a26", "3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2"
MLP, ATTENTION = ("gate_proj", "up_proj", "down_proj"), ("q_proj", "k_proj", "v_proj", "o_proj")


def sha(p):
    with open(p, "rb") as f: return hashlib.file_digest(f, "sha256").hexdigest()


def plan(rows, most, epoch, sizes=None, tokens=0):
    """[[unit, ...], ...]: a step's units, each the places of one question's facts (or a part of them that has both kinds); at most *most* facts a step.
    *tokens*: a question that is longer than one pass is cut to what a pass holds, what is to be given first."""
    rng, by, units = random.Random(epoch), defaultdict(list), []
    for i, r in enumerate(rows): by[r["ask"]].append(i)
    for ids in by.values():
        yes, no = ([i for i in ids if rows[i]["y"] == v] for v in (1, 0)); no = no or [i for i in ids if rows[i]["y"] is None]; rng.shuffle(yes); rng.shuffle(no); room = min(most, max(1, tokens // max(sizes[i] for i in ids))) if tokens else most
        parts = max(1, -(-len(ids) // room)); parts = min(parts, len(yes), len(no)) if yes and no and min(len(yes), len(no)) * room >= len(ids) else parts
        cut = [yes[k::parts] + no[k::parts] for k in range(parts)]; units += [u[a:a + room] for u in cut for a in range(0, len(u), room)]
    rng.shuffle(units); units.sort(key=lambda u: -len(u)); free = defaultdict(list)
    for u in units:
        room = next((k for k in range(len(u), most + 1) if free[k]), None); batch = free[room].pop() if room else []; batch.append(u); free[most - sum(map(len, batch))].append(batch)
    steps = [b for k in sorted(free) for b in free[k]]; rng.shuffle(steps); assert sorted(i for b in steps for u in b for i in u) == list(range(len(rows))); return steps


def kinds(rows, unit): return {rows[i]["y"] for i in unit}
def anchor_right(rows, unit, to): top = max(rows[i][to] for i in unit); return kinds(rows, unit) == {0, 1} and all(rows[i]["y"] for i in unit if rows[i][to] == top)


def passes(batch, sizes, tokens):
    """The units of a step in as few passes as hold *tokens*, padding counted; a unit is never cut."""
    out = []
    for u in sorted(batch, key=lambda u: -max(sizes[i] for i in u)):
        longest = max(sizes[i] for i in u)
        if out and (sum(map(len, out[-1])) + len(u)) * max(longest, max(sizes[i] for v in out[-1] for i in v)) <= tokens: out[-1].append(u)
        else: out.append([u])
    return out


def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ("mix", "src", "base", "adapter", "out")]
    for name, kind, default in (("epochs", int, 2), ("rate", float, 5e-5), ("fresh-rate", float, 2e-4), ("group", float, .25), ("kl", float, .25), ("hold", float, 0.), ("longest", int, 512), ("tokens", int, 6144), ("pairs", int, 16), ("steps", int, 0), ("warmup", int, 0), ("kl-to", str, "base"), ("probe", str, "")): p.add_argument(f"--{name}", type=kind, default=default)
    p.add_argument("--attn", action="store_true"); p.add_argument("--whole-vocabulary", action="store_true"); p.add_argument("--hold-new", action="store_true"); p.add_argument("--try-size", action="store_true"); p.add_argument("--cut", action="store_true"); p.add_argument("--no-checkpointing", action="store_true"); a = p.parse_args()
    os.environ.update(SEMANTIC_DB=str(Path(tempfile.gettempdir()) / "none.db"), SEMANTIC_STORE_ID="x", SEMANTIC_CACHE=tempfile.gettempdir(), SEMANTIC_LOG="", SEMANTIC_WIDE_HS="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    sys.path[:0] = [a.src, str(Path(a.src, "agents_memory_ledger/engine/semantic"))]
    import managed_server as server, torch, torch.nn.functional as F
    from torch import nn
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    assert sha(next(Path(a.base).glob("*.safetensors"))) == WEIGHTS and sha(a.adapter) == SHIPPED; torch.manual_seed(0); torch.cuda.set_per_process_memory_fraction(.95)  # under WSL and Windows a full card borrows the machine's memory and crawls, where it should say there is no room
    tok = AutoTokenizer.from_pretrained(a.base, local_files_only=True, trust_remote_code=False); assert [tok.encode(w, add_special_tokens=False) for w in ("no", "yes")] == [[w] for w in WORDS]
    prompt = lambda r: server.pair_prefix(server._JUDGE_HEAD, server._JUDGE_READINGS["strict"], r["q"]) + r["doc"] + server._JUDGE_TAIL
    def load(path): rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines()]; ids = tok([prompt(r) for r in rows], add_special_tokens=False, truncation=False, verbose=False)["input_ids"]; return rows, ids
    rows, ids = load(a.mix); fits = [i for i, x in enumerate(ids) if len(x) <= a.longest]; print(len(rows), "pairs;", len(rows) - len(fits), f"longer than {a.longest} tokens left out"); rows, ids = [rows[i] for i in fits], [ids[i] for i in fits]; sizes = list(map(len, ids))
    print("tokens: median, 90%, longest", sorted(sizes)[len(sizes) // 2], sorted(sizes)[len(sizes) * 9 // 10], max(sizes), "|", dict(Counter(("new" if r["new"] else "old", r["y"]) for r in rows)), flush=True)

    class Adapter(nn.Module):
        def __init__(self, inner):
            super().__init__(); self.base = inner; self.A, self.B = nn.Parameter(torch.empty(16, inner.in_features, device="cuda")), nn.Parameter(torch.zeros(inner.out_features, 16, device="cuda")); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        def forward(self, x): return self.base(x) + F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype))
    net = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, use_safetensors=True, local_files_only=True, trust_remote_code=False).requires_grad_(False).eval().cuda(); params, start_at = {}, load_file(a.adapter)
    for i, layer in enumerate(net.model.layers):
        for place, some in (("mlp", MLP), ("self_attn", ATTENTION if a.attn and hasattr(layer, "self_attn") else ())):
            for part in some:
                pair = Adapter(getattr(getattr(layer, place), part)); setattr(getattr(layer, place), part, pair)
                for k in "AB": params[f"model.layers.{i}.{place}.{part}.lora_{k}.weight"] = getattr(pair, k)
    fresh = [n for n in params if n not in start_at]
    with torch.no_grad():
        for n in params:
            if n in start_at: params[n].copy_(start_at.pop(n))
    assert not start_at and all("self_attn" in n for n in fresh) and {id(x) for x in params.values()} == {id(x) for x in net.parameters() if x.requires_grad}, "adapter tensors do not match"
    print(len(params) - len(fresh), "tensors go on from the shipped adapter,", len(fresh), "are new:", sorted({n.split(".")[2] for n in fresh}, key=int), flush=True); pad = tok.pad_token_id
    if not a.no_checkpointing: net.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False, "preserve_rng_state": False})

    def logits(some):
        w = max(map(len, some)); x = torch.tensor([[pad] * (w - len(r)) + r for r in some], device="cuda"); mask = torch.tensor([[0] * (w - len(r)) + [1] * len(r) for r in some], device="cuda")
        return net(input_ids=x, attention_mask=mask, use_cache=False, logits_to_keep=1).logits[:, -1].float()

    if a.try_size:
        full = lambda some: len(some) * max(sizes[i] for i in some)
        some = max(([i for u in some for i in u] for epoch in range(1, a.epochs + 1) for b in plan(rows, a.pairs, epoch, sizes, a.tokens * a.cut) for some in passes(b, sizes, a.tokens)), key=full)  # the largest pass this fit has, not one like it
        try: net.train(); [logits([ids[i] for i in some]).logsumexp(-1).mean().backward() for _ in range(2)]
        except RuntimeError as e: print(a.tokens, "tokens a pass: no room for", full(some), "|", type(e).__name__, str(e).splitlines()[0][:120], flush=True); sys.exit(3)  # under WSL a full card may say so as a driver's error
        print(a.tokens, "tokens a pass: the largest there is has", full(some), "of them,", len(some), "pairs, the longest", max(sizes[i] for i in some), "| peak", torch.cuda.max_memory_reserved() >> 20, "of", torch.cuda.get_device_properties(0).total_memory >> 20, "MiB", flush=True); return
    probe = load(a.probe) if a.probe else None
    def look(when):
        """How far the readings of the probe are from the shipped adapter's, by set and label, and how well they tell the two labels apart."""
        if not probe: return None
        net.eval(); order = sorted(range(len(probe[1])), key=lambda i: -len(probe[1][i])); at, got = 0, [0.] * len(order)  # the longest first: shortest first, no pass fits the blocks of the one before, and what is reserved outgrows the card
        with torch.no_grad():
            while at < len(order):
                some = order[at:at + max(1, min(16, a.tokens // len(probe[1][order[at]])))]; at += len(some); z = logits([probe[1][i] for i in some])
                for i, v in zip(some, (z[:, WORDS[1]] - z[:, WORDS[0]]).tolist()): got[i] = v
        by = defaultdict(list)
        for r, v in zip(probe[0], got): by[r["set"], r["y"]].append((v, r["was"]))
        out = {}
        for s in sorted({r["set"] for r in probe[0]}):
            yes, no = by[s, 1], by[s, 0]; auc = lambda k: sum((y[k] > n[k]) + .5 * (y[k] == n[k]) for y in yes for n in no) / max(1, len(yes) * len(no)); out[s] = dict(auc=round(auc(0), 4), auc_was=round(auc(1), 4), yes_moved=round(sum(v - w for v, w in yes) / max(1, len(yes)), 2), no_moved=round(sum(v - w for v, w in no) / max(1, len(no)), 2), missed=sum(v <= 0 for v, _ in yes), missed_was=sum(w <= 0 for _, w in yes), over=sum(v > 0 for v, _ in no), over_was=sum(w > 0 for _, w in no), yes=len(yes), no=len(no))
        print(when, json.dumps(out), "| peak MiB", torch.cuda.max_memory_reserved() >> 20, flush=True); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); net.train(); return out
    rates = [a.rate] + [a.fresh_rate] * bool(fresh); groups = [dict(params=[x for n, x in params.items() if n not in fresh], lr=a.rate)] + ([dict(params=[params[n] for n in fresh], lr=a.fresh_rate)] if fresh else [])
    opt, begun, done = torch.optim.AdamW(groups, weight_decay=0.0), time.monotonic(), 0; Path(a.out).mkdir(parents=True, exist_ok=False)
    log = dict(asked=vars(a), pairs=len(rows), new=sum(r["new"] for r in rows), mix=sha(a.mix), script=sha(__file__), fresh=len(fresh), before=look("before"), saved=[])
    for epoch in range(1, a.epochs + 1):
        net.train(); every, total, seen = plan(rows, a.pairs, epoch, sizes, a.tokens * a.cut), defaultdict(lambda: [0., 0]), {}
        for step, batch in enumerate(every, 1):
            for g, r in zip(opt.param_groups, rates): g["lr"] = r * min(1.0, (done + 1) / max(1, a.warmup))
            opt.zero_grad(set_to_none=True); n = max(1, sum(rows[i]["y"] is not None for u in batch for i in u)); mixed = sum(kinds(rows, u) == {0, 1} for u in batch); anchored = sum(anchor_right(rows, u, a.kl_to) for u in batch) if a.kl else 0; held = [i for u in batch for i in u if a.hold and (rows[i]["y"] is None or (a.hold_new or not rows[i]["new"]) and (rows[i]["was"] > 0) == bool(rows[i]["y"]))]
            kept = set(held)
            for some in passes(batch, sizes, a.tokens):
                flat = [i for u in some for i in u]; z = logits([ids[i] for i in flat]); s = z[:, WORDS[1]] - z[:, WORDS[0]]; each = F.cross_entropy(z, torch.tensor([WORDS[rows[i]["y"] or 0] for i in flat], device="cuda"), reduction="none") if a.whole_vocabulary else F.binary_cross_entropy_with_logits(s, torch.tensor([float(rows[i]["y"] or 0) for i in flat], device="cuda"), reduction="none"); each = each * torch.tensor([float(rows[i]["y"] is not None) for i in flat], device="cuda"); loss, at = each.sum() / n, 0
                for u in some:
                    chunk = s[at:at + len(u)]; at += len(u)
                    if kinds(rows, u) != {0, 1}: continue
                    listed = -chunk.log_softmax(0)[[k for k, i in enumerate(u) if rows[i]["y"]]].mean(); loss = loss + a.group * listed / mixed; total["list"][0] += listed.item(); total["list"][1] += 1
                    if a.kl and anchor_right(rows, u, a.kl_to):
                        kl = F.kl_div(chunk.log_softmax(0), torch.tensor([rows[i][a.kl_to] for i in u], device="cuda").log_softmax(0), reduction="sum", log_target=True); loss = loss + a.kl * kl / anchored; total["kl"][0] += kl.item(); total["kl"][1] += 1
                if mine := [k for k, i in enumerate(flat) if i in kept]:
                    far = (s[mine].clamp(-10, 10) - torch.tensor([max(-10., min(10., rows[flat[k]]["was"])) for k in mine], device="cuda")).square().sum(); loss = loss + a.hold * far / len(held); total["hold"][0] += far.item(); total["hold"][1] += len(mine)
                loss.backward()
                for i, v in zip(flat, each.tolist()): assert math.isfinite(v), "loss is not finite"
                for i, v in zip(flat, each.tolist()):
                    if rows[i]["y"] is None: continue
                    t = total[("new" if rows[i]["new"] else "old") + (" give" if rows[i]["y"] else " not")]; t[0] += v; t[1] += 1
            opt.step(); done += 1
            if step % 50 == 0 or done == a.steps: print(f"epoch {epoch} step {step}/{len(every)}", "lately", {k: round((s - seen.get(k, (0, 0))[0]) / max(1, n - seen.get(k, (0, 0))[1]), 4) for k, (s, n) in sorted(total.items())}, round(time.monotonic() - begun), "s, peak MiB", torch.cuda.max_memory_reserved() >> 20, flush=True); seen = {k: tuple(v) for k, v in total.items()}
            if done == a.steps: save_file({n: x.detach().cpu().contiguous() for n, x in params.items()}, str(Path(a.out, "check.safetensors"))); look("after"); return  # to be read by read_pairs.py: a check of the loss, no candidate
        path = Path(a.out, f"e{epoch}.safetensors"); save_file({n: x.detach().cpu().contiguous() for n, x in params.items()}, str(path))
        log["saved"].append(dict(epoch=epoch, loss={k: s / n for k, (s, n) in total.items()}, sha256=sha(path), seconds=round(time.monotonic() - begun), probe=look(f"epoch {epoch}"))); Path(a.out, "log.json").write_text(json.dumps(log, indent=1)); print("saved", epoch, flush=True)


if __name__ == "__main__": main()
