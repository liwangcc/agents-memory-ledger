"""Which way of reading is nearer the truth: every way against the same weights in float32, one pair at a time and unpadded. Then where
the time of packed.py goes.
    python probe.py <sample.json> <instinct-2b dir> <adapter.safetensors> <engine/semantic dir> <questions>"""
import json, os, sys, time
from pathlib import Path

sample, base, adapter, semantic, count = sys.argv[1:]
os.environ.update(SEMANTIC_DB="unused.sqlite", SEMANTIC_STORE_ID="offline", SEMANTIC_DEVICE="cuda", SEMANTIC_LOG="")
sys.path[:0] = [str(Path(__file__).resolve().parent), semantic]
import torch
if os.environ.get("NO_FLA"):
    import transformers.utils.import_utils as found
    found.is_flash_linear_attention_available = found.is_causal_conv1d_available = lambda: False
import instinct, managed_server as server, packed, wide_judge

asked = json.loads(Path(sample).read_text(encoding="utf-8")); asked = asked[::max(1, len(asked) // int(count))][:int(count)]
state = server.STATE["judge"] = instinct.judge("instinct-2b-int8", base, adapter); server.STATE["window"] = 4
tok, model, yes, no, dev = state
plain = instinct.Int8Linear.forward
scaled = lambda self, x: torch.nn.functional.linear(x, self.packed.to(x.dtype)) * self.scales
texts = {a["key"]: [server.pair_prefix(server._JUDGE_HEAD, server._JUDGE_READINGS["strict"], a["q"]) + d + server._JUDGE_TAIL for d in a["docs"]] for a in asked}
got = {}
for on in (False, True):
    wide_judge.switch(model, on)
    for name in ("now", "packed", "packed+out"):
        instinct.Int8Linear.forward = scaled if "out" in name else plain
        got[on, name] = [z for a in asked for z in (server._judge_whole(texts[a["key"]]) if name == "now" else packed.scores(model, tok, texts[a["key"]], yes, no))]
instinct.Int8Linear.forward = plain
torch.cuda.synchronize()
times = {}
def timed(name, f):
    def run(*a, **k):
        torch.cuda.synchronize(); t = time.perf_counter(); r = f(*a, **k); torch.cuda.synchronize(); times[name] = times.get(name, 0) + time.perf_counter() - t; return r
    return run
kept = {n: getattr(packed, n) for n in ("linear", "attention", "delta", "read", "Grid")}
for n, f in kept.items(): setattr(packed, n, timed(n, f))
solve = torch.linalg.solve_triangular; torch.linalg.solve_triangular = timed("solve", solve)
tk = timed("tokenize", tok); t = time.perf_counter()
for a in asked: packed.scores(model, lambda *x, **k: tk(*x, **k), texts[a["key"]], yes, no)
print("ms a question, each part waited for:", {k: round(v * 1000 / len(asked), 1) for k, v in times.items()}, "all", round((time.perf_counter() - t) * 1000 / len(asked)))
for n, f in kept.items(): setattr(packed, n, f)
torch.linalg.solve_triangular = solve
model.float(); model.model.embed_tokens.table = model.model.embed_tokens.table.float()
def exact(text):
    ids = tok([text], return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
    with torch.inference_mode(): z = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
    return float(z[yes] - z[no])
few = [(i, t) for i, t in enumerate(t for a in asked for t in texts[a["key"]])][::5]
for on in (False, True):
    wide_judge.switch(model, on); t0 = time.time(); truth = {i: exact(t) for i, t in few}
    print("adapter" if on else "base", len(truth), "pairs in float32,", round(time.time() - t0), "s")
    for name in ("now", "packed", "packed+out"):
        e = sorted((abs(got[on, name][i] - v), i) for i, v in truth.items()); g = [x for x, _ in e]
        print(f"  {name:11s} off by mean {sum(g) / len(g):.4f} p95 {g[int(.95 * len(g))]:.3f} max {g[-1]:.3f}", [(i, round(truth[i], 2), round(got[on, "now"][i], 2), round(got[on, "packed"][i], 2)) for _, i in e[-3:]])
