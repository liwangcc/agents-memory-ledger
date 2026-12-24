"""Where one reading spends its time on the card: five pairs of a short message, by operation, and what the parts of a layer cost.
    python by_operation.py <push-sets.json> <push-dev.jsonl> <src dir> <instinct-2b dir> <adapter.safetensors>"""
import json, os, statistics, sys, time
from pathlib import Path

sets, recorded, src, base, adapter = sys.argv[1:]
os.environ.update(SEMANTIC_DB="unused.sqlite", SEMANTIC_STORE_ID="offline", SEMANTIC_DEVICE="cuda", SEMANTIC_LOG="")
sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
import torch
from torch.profiler import ProfilerActivity, profile
import instinct, managed_server as server, one_pass

server.STATE["judge"] = instinct.judge("instinct-2b-int8", base, adapter); tok, model, *_ = server.STATE["judge"]; one_pass.keep(model, server._instruction())
store = json.loads(Path(sets).read_text(encoding="utf-8"))["dev"][0]; text = {m[0]: m[2] for m in store["messages"]}; doc = {n: f"{t}\nKeywords: {title}" for n, (title, t) in store["facts"].items()}
r = next(r for r in map(json.loads, Path(recorded).read_text(encoding="utf-8").splitlines()) if r["kind"] == "clean"); pairs = [server.pair_prefix(server._JUDGE_HEAD, server._JUDGE_READINGS["strict"], text[r["id"]]) + doc[f["f"]] + server._JUDGE_TAIL for f in r["whole"]["facts"][:5]]
ids = tok(pairs, add_special_tokens=False)["input_ids"]; print("tokens", [len(i) for i in ids])


def clock(f, n=12):
    out = []
    for _ in range(n + 3): torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); out.append((time.perf_counter() - t) * 1000)
    return statistics.median(out[3:])


read = lambda: one_pass.logits(model, ids).tolist(); print(f"a reading: {clock(read):.1f} ms")
for name in ("_linear", "_attend"):  # what a kind of mixer costs: the reading without it
    real = getattr(one_pass, name); setattr(one_pass, name, lambda m, x, *a, **k: torch.zeros_like(x)); print(f"without {name}: {clock(read):.1f} ms"); setattr(one_pass, name, real)
real = one_pass._delta
def still(q, k, v, decay, beta, steps, state, out): return state if len(steps) and len(state) == len(steps[0]) else state
one_pass._delta = still; print(f"without the delta rule: {clock(read):.1f} ms"); one_pass._delta = real
mlps = [layer.mlp for layer in model.model.layers]; forward = type(mlps[0]).forward; type(mlps[0]).forward = lambda self, x: x; print(f"without the MLPs: {clock(read):.1f} ms"); type(mlps[0]).forward = forward
plain = instinct.Int8Linear.forward; held = {id(m): (m.packed * m.scales[:, None]) for m in model.modules() if isinstance(m, instinct.Int8Linear)} if torch.cuda.mem_get_info()[0] > 5 << 30 else None
if held: instinct.Int8Linear.forward = lambda self, x: torch.nn.functional.linear(x, held[id(self)]); print(f"with the weights unpacked beforehand: {clock(read):.1f} ms"); instinct.Int8Linear.forward = plain; del held
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p: read(); torch.cuda.synchronize()
print(p.key_averages().table(sort_by="self_cuda_time_total", row_limit=16, max_name_column_width=44)); os._exit(0)
