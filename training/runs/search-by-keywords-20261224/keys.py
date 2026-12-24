"""Searches of a few words instead of a question: what the product shows when the words go to the judge and the vectors as they are, and put otherwise.
    python keys.py run <sets.json> <questions.jsonl> <keys.jsonl> <src dir> <bge-m3 dir> <instinct-2b dir> <adapter.safetensors> <out.jsonl> <way> [way ...]
    python keys.py report <out.jsonl> ...         counts only
    python keys.py rules <out.jsonl> ...          the words' own readings under a narrower gap or a floor for what follows the best
    python keys.py product <out.jsonl> ...        a run of the new source: what it gave, beside what main's rule makes of the same readings
sets: {set: [{store, facts: {name: text}, questions: [{key, q, gold}]}]}; questions: {id: "set|store|key", question}; keys: {id, q}. A way is one of WAYS,
or "question": the question itself. Everything else is the product's: both rounds, its rule, its checks."""
import json, os, sys, tempfile, threading, time
from contextlib import closing
from pathlib import Path

ZH = lambda q: any("一" <= c <= "鿿" for c in q)
WAYS = {"words": lambda q: q, "notes": lambda q: f"关于「{q}」的记录" if ZH(q) else f"Notes about {q}", "know": lambda q: f"关于「{q}」，之前记过什么？" if ZH(q) else f"What do we know about {q}?",
        "decided": lambda q: f"「{q}」是怎么定的，有什么要注意的？" if ZH(q) else f"What was decided about {q}, and what should I watch for?"}


def run(sets, questions, keys, src, bge, base, adapter, out, *ways):
    work = Path(tempfile.mkdtemp())
    os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                      SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
    sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
    import managed_server as server
    server.load_model(); server.load_judge(); server.wide_judge.load(server.STATE, None, "instinct-2b-int8", True, lambda *a: print("wide judge:", *a)); assert server.STATE["wide_profile"] and server.STATE["one_pass"]
    from agents_memory_ledger import config, sidecar
    from agents_memory_ledger.core import Memory
    from agents_memory_ledger.engine.semantic import wide_recall
    lines = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    question, key, start, asked = {q["id"]: q["question"] for q in lines(questions)}, {k["id"]: k["q"] for k in lines(keys)}, time.time(), 0; assert set(question) == set(key), "the keys do not match the questions"
    done = {(r["id"], r["way"]) for r in lines(out)} if Path(out).exists() else set(); wide_recall.TIMEOUT = 60.0
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http, open(out, "a", encoding="utf-8", newline="\n") as log:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        for name, stores in json.loads(Path(sets).read_text(encoding="utf-8")).items():
            for store in stores:
                todo = [(f"{name}|{store['store']}|{q['key']}", q["gold"]) for q in store["questions"] if f"{name}|{store['store']}|{q['key']}" in question]; todo = [(i, g, w) for i, g in todo for w in ways if (i, w) not in done]
                if not todo: continue
                with tempfile.TemporaryDirectory(prefix="keys-") as tmp:
                    root = Path(tmp); s = config.engine_settings(config.load(root, {}))
                    s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_wide=True, semantic_expand=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=60000)
                    with closing(Memory(root, s, mapped_facts=False)) as mem:
                        server.DB = Path(mem.provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}
                        for f, text in store["facts"].items():
                            a = mem.call("fact_store", dict(action="add", title=f, content=text, keywords=[], origin="said"))
                            if a.get("status") == "added": names[a["fact_id"]] = f
                        server.sync(); read, ask = {}, mem.provider._wide_scores; mem.recall("warm up the words of this store", agent="bench", session_id="warm", source="explicit")
                        while mem.provider._widener and mem.provider._widener._learning.locked(): time.sleep(.2)
                        mem.provider._wide_scores = lambda *a, **k: (rows := ask(*a, **k), read.update({names[r["fact_id"]]: round(r["strict"], 4) for r in rows}))[0]
                        for i, gold, way in todo:
                            wide_recall.put = WAYS.get(way, lambda q: q); read.clear(); got = mem.recall(question[i] if way == "question" else key[i], agent="bench", session_id=f"{way}|{i}", source="explicit"); asked += 1
                            log.write(json.dumps(dict(id=i, way=way, yes=gold, degraded=got.get("degraded_reason") if got["degraded"] else "", shown=[names[f] for f in got["fact_ids"]], read=dict(read))) + "\n")
                        log.flush()
                print(name, store["store"], len(names), "facts |", asked, "searches", round(time.time() - start), "s", flush=True)
        http.shutdown()
    print("finished", flush=True); os._exit(0)


def interval(d, groups, n=4000):
    import numpy as np
    by = {}
    for x, g in zip(d, groups): by[g] = by.get(g, 0) + x
    v = np.array(list(by.values())); s = np.sort(v[np.random.default_rng(0).integers(0, len(v), (n, len(v)))].sum(1)); return f"({s[n // 40]:+d} to {s[-n // 40 - 1]:+d})"


def report(*paths):
    for p in paths:
        rows = [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines()]; ways = list(dict.fromkeys(r["way"] for r in rows)); by = {w: {r["id"]: r for r in rows if r["way"] == w and not r["degraded"]} for w in ways}; ids = [i for i in by[ways[0]] if all(i in by[w] for w in ways)]
        for part in ("", "locomo", "long|en", "long|zh"):
            some = [i for i in ids if i.startswith(part)]
            if not some: continue
            tell = lambda w: [(len(set(by[w][i]["shown"]) & set(by[w][i]["yes"])) > 0, set(by[w][i]["yes"]) <= set(by[w][i]["shown"]), len(set(by[w][i]["shown"]) - set(by[w][i]["yes"]))) for i in some]; base, g = tell("words"), [i.rsplit("|", 1)[0] for i in some]
            print(f"== {Path(p).stem} {part or 'all'}: {len(some)} searches, all with evidence")
            for w in ways:
                t = tell(w); d = [[int(a[k]) - int(b[k]) for a, b in zip(t, base)] for k in range(3)]
                print(f"   {w:9s} hit {sum(x[0] for x in t)}, all of it {sum(x[1] for x in t)}, other facts {sum(x[2] for x in t)}" + ("" if w == "words" else f" | against the words: hit {sum(d[0]):+d} {interval(d[0], g)}, all {sum(d[1]):+d} {interval(d[1], g)}, others {sum(d[2]):+d} {interval(d[2], g)}"))


def shown(read, gap, rest, floor=-2.5, last=(2.0, .1), cap=5):
    """wide_recall.decide over one search's readings"""
    out, best = [], None
    for f, s in sorted(read.items(), key=lambda x: -x[1]):
        room = min(gap, last[0] + last[1] * best) if last and len(out) == cap - 1 else gap
        if len(out) >= cap or s < floor or out and s < rest or best is not None and s < best - room: break
        best = s if best is None else best; out.append(f)
    return out


def rules(*paths):
    for p in paths:
        rows = [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines()]; rows = [r for r in rows if r["way"] == "words" and not r["degraded"]]; g = [r["id"].rsplit("|", 1)[0] for r in rows]
        tell = lambda *rule, **k: [(len((s := set(shown(r["read"], *rule, **k))) & (y := set(r["yes"]))) > 0, y <= s, len(s - y), len(s & y)) for r in rows]; base = tell(3.0, -99)
        print(f"== {Path(p).stem}: {len(rows)} searches of a few words | gap 3: hit {sum(b[0] for b in base)}, all {sum(b[1] for b in base)}, right {sum(b[3] for b in base)}, others {sum(b[2] for b in base)}")
        for name, rule in {"gap 2.5": (2.5, -99), "gap 2": (2.0, -99), "gap 1.5": (1.5, -99), "gap 1": (1.0, -99), "rest from -1.5": (3.0, -1.5), "rest from -1": (3.0, -1.0), "rest from -0.5": (3.0, -.5), "rest from 0": (3.0, 0.0), "gap 2, rest from -1": (2.0, -1.0), "gap 2.5, rest from -1": (2.5, -1.0)}.items():
            t = tell(*rule); d = [[int(a[i]) - int(b[i]) for a, b in zip(t, base)] for i in range(4)]; print(f"   {name:22s} hit {sum(d[0]):+d} {interval(d[0], g)}, all {sum(d[1]):+d} {interval(d[1], g)}, right {sum(d[3]):+d}, others {sum(d[2]):+d} {interval(d[2], g)}")


def product(*paths):
    for p in paths:
        rows = [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines()]; rows = [r for r in rows if r["way"] == "words" and not r["degraded"]]; g = [r["id"].rsplit("|", 1)[0] for r in rows]
        tell = lambda given: [(bool(set(s) & set(r["yes"])), set(r["yes"]) <= set(s), len(set(s) & set(r["yes"])), len(set(s) - set(r["yes"]))) for s, r in zip(given, rows)]; old, new = tell([shown(r["read"], 3.0, -99, last=None) for r in rows]), tell([r["shown"] for r in rows])
        print(f"== {Path(p).stem}: {len(rows)} searches |", " | ".join(f"{name} {sum(x[i] for x in old)} -> {sum(x[i] for x in new)} {interval([int(b[i]) - int(a[i]) for a, b in zip(old, new)], g)}" for i, name in enumerate(("hit", "all", "right", "others"))))


if __name__ == "__main__": dict(run=run, report=report, rules=rules, product=product)[sys.argv[1]](*sys.argv[2:])
