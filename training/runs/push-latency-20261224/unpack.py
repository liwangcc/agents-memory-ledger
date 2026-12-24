"""What unpacking the INT8 weights costs in every reading, and whether one kernel does it as well as two.
    python unpack.py <src dir> <instinct-2b dir> <adapter.safetensors>"""
import os, statistics, sys, time
from pathlib import Path

src, base, adapter = sys.argv[1:]; os.environ.update(SEMANTIC_DB="unused.sqlite", SEMANTIC_STORE_ID="offline", SEMANTIC_DEVICE="cuda", SEMANTIC_LOG="")
sys.path[:0] = [str(Path(src, "agents_memory_ledger/engine/semantic"))]
import torch
from torch.nn import functional as F
import instinct, managed_server as server, one_pass

tok, model, yes, no, _ = instinct.judge("instinct-2b-int8", base, adapter); layers = [m for m in model.modules() if isinstance(m, instinct.Int8Linear)]; print(len(layers), "layers,", sum(m.packed.numel() for m in layers) / 1e9, "billion weights")
two, one = (lambda m, t: m.packed.to(t) * m.scales[:, None]), (lambda m, t: m.packed * m.scales[:, None])
with torch.inference_mode():
    print("the same numbers from both:", all(torch.equal(two(m, torch.bfloat16), one(m, torch.bfloat16)) for m in layers), "dtype", one(layers[0], None).dtype)

    def clock(f, times=12):
        out = []
        for _ in range(times): torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); out.append((time.perf_counter() - t) * 1000)
        return round(statistics.median(out[2:]), 1)
    for name, how in (("two kernels", two), ("one kernel", one)): print(f"unpacking every layer once, {name}: {clock(lambda: [how(m, torch.bfloat16) for m in layers])} ms")
    text = server.pair_prefix(server._JUDGE_HEAD, server._JUDGE_READINGS["strict"], "把新版本推到测试机上，推完告诉我") + "{} 重启前要先切走流量，九点到十一点不能动，端口是 8090。" * 3 + server._JUDGE_TAIL
    ids = {n: tok([text.format(*[f"box-{i}"] * 3) for i in range(n)], add_special_tokens=False)["input_ids"] for n in (1, 5, 10)}; was = instinct.Int8Linear.forward
    for name, forward in (("as now", was), ("one kernel", lambda self, x: F.linear(x, self.packed * self.scales[:, None])), ("as now, again", was)):
        instinct.Int8Linear.forward = forward; print(f"a reading, {name}:", {n: clock(lambda: one_pass.logits(model, t).tolist()) for n, t in ids.items()}, "ms for so many pairs of", len(ids[1][0]), "tokens; peak", torch.cuda.max_memory_allocated() >> 20, "MiB"); torch.cuda.reset_peak_memory_stats()
    a = one_pass.logits(model, ids[10]); instinct.Int8Linear.forward = lambda self, x: F.linear(x, self.packed * self.scales[:, None]); print("logits equal:", torch.equal(a, one_pass.logits(model, ids[10])))
os._exit(0)
