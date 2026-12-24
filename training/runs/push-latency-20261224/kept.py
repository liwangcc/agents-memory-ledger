"""What it saves to read the instruction once for all requests, and what it changes: the same pairs with and without it, in turn.
    python kept.py <push-sets.json> <push-five-fixed.jsonl> <src dir> <instinct-2b dir> <adapter.safetensors> [messages a kind]"""
import json, os, statistics, sys, time
from pathlib import Path

sets, recorded, src, base, adapter, *more = sys.argv[1:]; count = int(more[0]) if more else 20
os.environ.update(SEMANTIC_DB="unused.sqlite", SEMANTIC_STORE_ID="offline", SEMANTIC_DEVICE="cuda", SEMANTIC_LOG="", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter)
sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
import torch
import instinct, managed_server as server, one_pass, wide_judge
from agents_memory_ledger import user_input
from agents_memory_ledger.engine.semantic import judged_recall, pieces

server.STATE["judge"] = instinct.judge("instinct-2b-int8", base, adapter); tok, model, yes, no, _ = server.STATE["judge"]; head = server._instruction(); print(len(head), "tokens kept")
store = json.loads(Path(sets).read_text(encoding="utf-8"))["dev"][0]; text = {m[0]: m[2] for m in store["messages"]}; doc = {n: f"{t}\nKeywords: {title}" for n, (title, t) in store["facts"].items()}; every = list(doc)
pair = lambda q, f: server.pair_prefix(server._JUDGE_HEAD, server._JUDGE_READINGS["strict"], q) + doc[f] + server._JUDGE_TAIL


def by_query(pairs):
    out = {}
    for q, f in pairs: out.setdefault(q, []).append(pair(q, f))
    return list(out.values())


rows = [r for r in map(json.loads, Path(recorded).read_text(encoding="utf-8").splitlines())]; kinds = {"alone": [r for r in rows if r["kind"] == "clean"], "long": [r for r in rows if r["kind"] != "clean" and r.get("pieces")]}; got, off = {}, {}
for kind, some in kinds.items():
    some = some[::max(1, len(some) // count)][:count]
    for n, r in enumerate(some[:4] + some):
        q = user_input.ends(text[r["id"]], 500); near = [f["f"] for f in r["whole"]["facts"][:5]]; cut = pieces.split(text[r["id"]]); hop = judged_recall.two_hop_query(q, [{"content": doc[f]} for f in near[:1]])
        ways = {f"{kind}: five facts": [[pair(q, f) for f in near]], f"{kind}: the second hop's five": [[pair(hop, f) for f in every[n:n + 5]]]}
        if kind == "long": ways["long: with its sentences"] = ways["long: five facts"] + by_query([(cut[min(p["q"], len(cut) - 1)], p["f"]) for p in r["pieces"][:5]])
        elif n % 4 == 0: ways["alone: a search's 60, no adapter"] = [[pair(q, f) for f in every[n:n + 60]]]
        for w, groups in ways.items():
            ids, z = [tok(g, add_special_tokens=False)["input_ids"] for g in groups], {}; wide_judge.switch(model, "search" not in w)
            for on in ((False, True) if n % 2 else (True, False)):
                kept = model.__dict__.pop("recall_opening", None)
                if on: model.recall_opening = head; model.__dict__.setdefault("recall_left", {})
                torch.cuda.synchronize(); t = time.perf_counter(); out = one_pass.logits(model, ids); z[on] = (out[:, yes] - out[:, no]).tolist()
                if n >= 4: got.setdefault((w, on), []).append((time.perf_counter() - t) * 1000)
            off.setdefault(w, []).extend(abs(a - b) for a, b in zip(z[False], z[True])); got.setdefault((w, "tokens"), []).append(sum(map(len, (i for g in ids for i in g))))
for w in off: a, b = statistics.median(got[w, False]), statistics.median(got[w, True]); print(f"{w:36s} {a:6.1f} -> {b:6.1f} ms ({(b - a) / a:+.0%}), {len(got[w, True])} times | the readings differ by at most {max(off[w]):.3f}, mean {statistics.mean(off[w]):.3f}")
print("kept in memory:", sum(t.numel() * t.element_size() for left in model.recall_left.values() for layer in left for t in layer) >> 20, "MiB; peak", torch.cuda.max_memory_allocated() >> 20, "MiB"); os._exit(0)
