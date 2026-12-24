"""Two versions of one_pass.py on the same pairs, in turn: milliseconds a reading, and how far their readings lie apart.
    python readers.py <push-sets.json> <push-dev.jsonl> <src dir> <instinct-2b dir> <adapter.safetensors> <before.py> <after.py>[:WIDTH] ... [messages]"""
import importlib.util, json, os, statistics, sys, time
from pathlib import Path

sets, recorded, src, base, adapter, *files = sys.argv[1:]; count = int(files.pop()) if files[-1].isdigit() else 12
os.environ.update(SEMANTIC_DB="unused.sqlite", SEMANTIC_STORE_ID="offline", SEMANTIC_DEVICE="cuda", SEMANTIC_LOG="")
sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
import torch
import instinct, managed_server as server, wide_judge
from agents_memory_ledger import user_input
from agents_memory_ledger.engine.semantic import judged_recall, pieces

server.STATE["judge"] = instinct.judge("instinct-2b-int8", base, adapter); tok, model, yes, no, _ = server.STATE["judge"]; head, readers = server._instruction(), {}
for f in files:
    path, _, width = f.partition("@"); spec = importlib.util.spec_from_file_location("reader" + str(len(readers)), path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); m.WIDTH = int(width or m.WIDTH); readers[Path(path).stem + (f" {width}" if width else "")] = m
store = json.loads(Path(sets).read_text(encoding="utf-8"))["dev"][0]; text = {m[0]: m[2] for m in store["messages"]}; doc = {n: f"{t}\nKeywords: {title}" for n, (title, t) in store["facts"].items()}; every = list(doc)
pair = lambda q, f: server.pair_prefix(server._JUDGE_HEAD, server._JUDGE_READINGS["strict"], q) + doc[f] + server._JUDGE_TAIL


def by_query(pairs):
    out = {}
    for q, f in pairs: out.setdefault(q, []).append(pair(q, f))
    return list(out.values())


rows = [json.loads(l) for l in Path(recorded).read_text(encoding="utf-8").splitlines()]; kinds = {"alone": [r for r in rows if r["kind"] == "clean"], "long": [r for r in rows if r["kind"] != "clean" and r.get("pieces")]}; got, off, kept, first = {}, {}, {}, next(iter(readers))
for kind, some in kinds.items():
    some = some[::max(1, len(some) // count)][:count]
    for n, r in enumerate(some[:3] + some):
        q = user_input.ends(text[r["id"]], 500); near = [f["f"] for f in r["whole"]["facts"][:5]]; cut = pieces.split(text[r["id"]]); hop = judged_recall.two_hop_query(q, [{"content": doc[f]} for f in near[:1]])
        ways = {"alone: five facts": [[pair(q, f) for f in near]], "alone: the second hop's five": [[pair(hop, f) for f in every[n:n + 5]]]} if kind == "alone" else {"long: with its sentences": [[pair(q, f) for f in near]] + by_query([(cut[min(p["q"], len(cut) - 1)], p["f"]) for p in r["pieces"][:5]])}
        if kind == "alone" and n % 4 == 0: ways["a search's 60, no adapter"] = [[pair(q, f) for f in every[n:n + 60]]]
        for w, groups in ways.items():
            ids, z = [tok(g, add_special_tokens=False)["input_ids"] for g in groups], {}; wide_judge.switch(model, "search" not in w)
            for name in (list(readers) if n % 2 else list(readers)[::-1]):
                model.recall_opening, model.recall_left = head, kept.setdefault(name, {}); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.perf_counter(); out = readers[name].logits(model, ids); z[name] = (out[:, yes] - out[:, no]).tolist()
                if n >= 3: got.setdefault((w, name), []).append((time.perf_counter() - t) * 1000); got.setdefault((w, name, "peak"), []).append(torch.cuda.max_memory_allocated() >> 20)
            for name in readers: off.setdefault((w, name), []).extend(b - a for a, b in zip(z[first], z[name]))
for w in dict.fromkeys(k[0] for k in off):
    a = statistics.median(got[w, first])
    for name in readers: b, d = statistics.median(got[w, name]), off[w, name]; print(f"{w:32s} {name:22s} {b:6.1f} ms ({(b - a) / a:+.0%}) over {len(got[w, name])} | apart from the first at most {max(map(abs, d)):.3f}, mean {statistics.mean(d):+.4f} | peak {max(got[w, name, 'peak'])} MiB")
os._exit(0)
