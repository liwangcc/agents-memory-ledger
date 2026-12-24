"""What a reading costs on this machine by how the pairs are put together: a long message's five facts, its sentences' five pairs, and the message
once more after 400 characters of other words with five facts, one request after another or beside each other in one pass.
    python passes.py <push-sets.json> <push-five-fixed.jsonl> <src dir> <instinct-2b dir> <adapter.safetensors> [messages]"""
import json, os, statistics, sys, time
from pathlib import Path

sets, recorded, src, base, adapter, *more = sys.argv[1:]; count = int(more[0]) if more else 20
os.environ.update(SEMANTIC_DB="unused.sqlite", SEMANTIC_STORE_ID="offline", SEMANTIC_DEVICE="cuda", SEMANTIC_LOG="")
sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
import torch
import instinct, managed_server as server, one_pass
from agents_memory_ledger import user_input
from agents_memory_ledger.engine.semantic import pieces

tok, model, yes, no, _ = instinct.judge("instinct-2b-int8", base, adapter); store = json.loads(Path(sets).read_text(encoding="utf-8"))["dev"][0]; text = {m[0]: m[2] for m in store["messages"]}
doc = {n: f"{t}\nKeywords: {title}" for n, (title, t) in store["facts"].items()}
pair = lambda q, f: server.pair_prefix(server._JUDGE_HEAD, server._JUDGE_READINGS["strict"], q) + doc[f] + server._JUDGE_TAIL


def by_query(pairs):
    out = {}
    for q, f in pairs: out.setdefault(q, []).append(pair(q, f))
    return list(out.values())


def clock(calls, tokens=None):
    """milliseconds for these requests one after another, each a list of groups; tokenizing left out. And yes minus no of every pair."""
    ids = [[tok(g, add_special_tokens=False)["input_ids"] for g in groups] for groups in calls]; one_pass.TOKENS = tokens or 2048; torch.cuda.synchronize(); t = time.perf_counter(); out = [one_pass.logits(model, i) for i in ids]; got = [(z[:, yes] - z[:, no]).tolist() for z in out]
    return (time.perf_counter() - t) * 1000, [v for g in got for v in g]


rows = [r for r in map(json.loads, Path(recorded).read_text(encoding="utf-8").splitlines()) if r.get("pieces")]; rows = rows[::max(1, len(rows) // count)][:count]; got, off = {}, {}
for n, r in enumerate(rows[:3] + rows):
    q = user_input.ends(text[r["id"]], 500); cut = pieces.split(text[r["id"]]); near = [f["f"] for f in r["whole"]["facts"][:5]]; talk = user_input.ends(text[rows[(n + 7) % len(rows)]["id"]], 400)
    whole, part, said = [[pair(q, f) for f in near]], by_query([(cut[min(p["q"], len(cut) - 1)], p["f"]) for p in r["pieces"][:5]]), [[pair(f"{talk}\n{q}", f) for f in near]]
    ways = {"the message": [whole], "the message, then its sentences": [whole, part], "both beside each other": [whole + part], "message, sentences, in context": [whole, part, said], "all three beside each other": [whole + part + said], "message, in context": [whole, said], "those two beside each other": [whole + said]}
    alone = None
    for w, calls in ways.items():
        for limit in ((None,) if len(calls) > 1 or w == "the message" else (2048, 4096)):
            ms, z = clock(calls, limit); name = w + (f", {limit} a pass" if limit else "")
            if w == "message, sentences, in context": alone = z
            if w == "all three beside each other": off.setdefault(name, []).extend(abs(a - b) for a, b in zip(alone, z))
            if n >= 3: got.setdefault(name, []).append(ms)
for w, v in got.items(): print(f"{w:46s} median {statistics.median(v):6.1f} ms  p95 {sorted(v)[int(.95 * (len(v) - 1))]:6.1f}")
for w, v in off.items(): print(f"{w}: from the readings one after another at most {max(v):.3f}, mean {statistics.mean(v):.3f}")
print("peak", torch.cuda.max_memory_allocated() >> 20, "MiB"); os._exit(0)
