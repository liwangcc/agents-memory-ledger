"""Seconds a question and logits of the ways to read a pool, on the pairs of build.py. A model, a GPU, no store.
    python bench.py <sample.json> <instinct-2b dir> <adapter.safetensors> <engine/semantic dir> <out.json> <way> [way ...]
Ways: now (the product of main), solve (its inverse by a triangular solve), out (INT8 scales on the output), tokens (2,048 tokens a
batch whatever the pairs), packed (packed.py), and joined with + ; "adapter:" before a way reads with the recall adapter on."""
import json, os, statistics, sys, time
from pathlib import Path

sample, base, adapter, semantic, out, *ways = sys.argv[1:]
os.environ.update(SEMANTIC_DB="unused.sqlite", SEMANTIC_STORE_ID="offline", SEMANTIC_DEVICE="cuda", SEMANTIC_LOG="")
sys.path[:0] = [str(Path(__file__).resolve().parent), semantic]
import torch
import transformers
if os.environ.get("NO_FLA"):  # the Windows runtime has neither library
    import transformers.utils.import_utils as found
    found.is_flash_linear_attention_available = found.is_causal_conv1d_available = lambda: False
import instinct, managed_server as server, one_pass, packed, wide_judge

asked = json.loads(Path(sample).read_text(encoding="utf-8"))[::int(os.environ.get("EVERY", "1"))]
start = time.time()
state = server.STATE["judge"] = instinct.judge("instinct-2b-int8", base, adapter)
tok, model, yes, no, dev = state
print("transformers", transformers.__version__, "torch", torch.__version__, "loaded in", round(time.time() - start), "s", flush=True)
plain_linear, torch_rule = instinct.Int8Linear.forward, None


def scaled(self, x):
    return torch.nn.functional.linear(x, self.packed.to(x.dtype)) * self.scales


def solved(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **_):
    q, k, v = (t.transpose(1, 2) for t in (packed.unit(query), packed.unit(key), value.float()))
    first = q.new_zeros(q.shape[0], q.shape[1], q.shape[3], v.shape[3]) if initial_state is None else initial_state.float()
    y, last = packed.delta(q, k, v, g.float().transpose(1, 2), beta.float().transpose(1, 2), first, output_final_state)
    return y.transpose(1, 2).to(query.dtype), last if output_final_state else None


def run(way, q, docs):
    parts = way.removeprefix("adapter:").split("+")
    prefix = server.pair_prefix(server._JUDGE_HEAD, server._JUDGE_READINGS["strict"], q)
    texts = [prefix + d + server._JUDGE_TAIL for d in docs]
    if "packed" in parts:
        return packed.scores(model, tok, texts, yes, no)
    if parts[0].startswith("line"):  # the product's one_pass.py; line2048: that many tokens a pass; w32: rows solved 32 tokens at a time
        one_pass.TOKENS = int(parts[0][4:] or 4096); one_pass.WIDTH = next((int(p[1:]) for p in parts if p[0] == "w"), 64)
        z = one_pass.logits(model, tok(texts, add_special_tokens=False)["input_ids"])
        return (z[:, yes] - z[:, no]).tolist()
    server.STATE["window"] = 4
    if "tokens" in parts:
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        z = server._last_logits(model, enc, dev, max(1, 2048 // enc["input_ids"].shape[1]))
        return (z[:, yes] - z[:, no]).tolist()
    return server._judge_whole(texts)


rules = [m for m in model.modules() if hasattr(m, "chunk_gated_delta_rule")]  # Transformers 5.8 keeps it on the layer
kept, result = [m.chunk_gated_delta_rule for m in rules], {}
for way in ways:
    parts = way.removeprefix("adapter:").split("+")
    instinct.Int8Linear.forward = scaled if "out" in parts else plain_linear
    for m, f in zip(rules, kept):
        m.chunk_gated_delta_rule = solved if "solve" in parts else f
    wide_judge.switch(model, way.startswith("adapter:"))
    for a in asked[:2]:
        run(way, a["q"], a["docs"])
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); held = torch.cuda.memory_allocated(); ms, got = [], []
    for a in asked:
        t = time.perf_counter(); got.append(run(way, a["q"], a["docs"])); ms.append((time.perf_counter() - t) * 1000)
    result[way] = got
    first = result[next(w for w in result if w.startswith("adapter:") == way.startswith("adapter:"))]
    gaps = sorted(abs(x - y) for g, f in zip(got, first) for x, y in zip(g, f))
    was = sorted(abs(x - y) for g, a in zip(got, asked) for x, y in zip(g, a["was"])) if not way.startswith("adapter:") else [0]
    print(f"{way:24s} ms p50 {statistics.median(ms):7.0f} p95 {sorted(ms)[int(.95 * len(ms))]:7.0f} | peak +{(torch.cuda.max_memory_allocated() - held) / 2**20:5.0f} MiB | gap to the first way: mean {sum(gaps) / len(gaps):.3f} p99 {gaps[int(.99 * len(gaps))]:.3f} max {gaps[-1]:.3f} | to 2026-12-20: mean {sum(was) / len(was):.3f} max {was[-1]:.3f}", flush=True)
Path(out).write_text(json.dumps(result))
