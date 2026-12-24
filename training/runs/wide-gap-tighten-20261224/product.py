"""Whole libraries searched through the product as a model does (source explicit, the second round on), with this checkout's rule: what is shown,
and every reading of both rounds, so that main's rule can be laid over the same readings.
    python product.py run <sets.json> <src dir> <bge-m3 dir> <instinct-2b dir> <adapter.safetensors> <out.jsonl> <set>
    python product.py report <out.jsonl> [out.jsonl ...]            in the checkout; counts only"""
import json, os, sys, tempfile, threading, time
from contextlib import closing
from pathlib import Path


def run(sets, src, bge, base, adapter, out, which):
    work = Path(tempfile.mkdtemp())
    os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                      SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
    sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
    import managed_server as server
    server.load_model(); server.load_judge(); server.wide_judge.load(server.STATE, None, "instinct-2b-int8", True, lambda *a: print("wide judge:", *a))
    assert server.STATE["wide_profile"] and server.STATE.get("one_pass"), "the wide judge or the one-pass reader is missing"
    from agents_memory_ledger import config, sidecar
    from agents_memory_ledger.core import Memory
    from agents_memory_ledger.engine.semantic import wide_recall
    print("rule", wide_recall.RULES["instinct-2b-int8", None]); wide_recall.TIMEOUT = 60.0; start, asked = time.time(), 0
    done = {json.loads(l)["id"] for l in Path(out).read_text(encoding="utf-8").splitlines()} if Path(out).exists() else set()
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http, open(out, "a", encoding="utf-8", newline="\n") as log:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        for store in json.loads(Path(sets).read_text(encoding="utf-8"))[which]:
            todo = [q for q in store["questions"] if q["key"] not in done]
            if not todo: continue
            with tempfile.TemporaryDirectory(prefix="wide-") as tmp:
                root = Path(tmp); s = config.engine_settings(config.load(root, {}))
                s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_wide=True, semantic_expand=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=60000, semantic_two_hop=False)
                with closing(Memory(root, s, mapped_facts=False)) as mem:
                    server.DB = Path(mem.provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}
                    for name, text in store["facts"].items():
                        a = mem.call("fact_store", dict(action="add", title=name, content=text, keywords=[], origin="said"))
                        if a.get("status") == "added": names[a["fact_id"]] = name
                    server.sync(); read, rounds, ask = {}, [], mem.provider._wide_scores
                    mem.recall("warm up the words of this store", agent="bench", session_id="warm", source="explicit")
                    while mem.provider._widener and mem.provider._widener._learning.locked(): time.sleep(.2)  # the store's words are learned beside the first search

                    def scores(query, ids, depth, health, *left):
                        rows = ask(query, ids, depth, health, *left); rounds.append(len(rows)); read.update({names[r["fact_id"]]: round(r["strict"], 4) for r in rows}); return rows
                    mem.provider._wide_scores = scores
                    for q in todo:
                        read.clear(); rounds.clear(); got = mem.recall(q["q"], agent="bench", session_id=q["key"], source="explicit"); asked += 1
                        log.write(json.dumps(dict(id=q["key"], store=store["store"], yes=q["gold"], degraded=got.get("degraded_reason") if got["degraded"] else "", shown=[names[i] for i in got["fact_ids"]], rounds=list(rounds), read=dict(read))) + "\n")
                    log.flush()
            print(which, store["store"], len(names), "facts |", asked, "questions", round(time.time() - start), "s", flush=True)
        http.shutdown()
    print("finished", flush=True); os._exit(0)


def report(*paths):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src")); import numpy as np, tighten
    from agents_memory_ledger.engine.semantic import wide_recall
    now, new = (3.0, -2.5, None), wide_recall.RULES["instinct-2b-int8", None]
    for p in paths:
        rows = [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines()]; late = sum(bool(r["degraded"]) for r in rows); rows = [r for r in rows if not r["degraded"]]
        def lay(r, rule): names = list(r["read"]); return [names[i] for i in wide_recall.decide([dict(fact_id=n, strict=r["read"][k]) for n, k in enumerate(names)], lambda _: True, *rule)[0]]
        same = sum(set(lay(r, new)) == set(r["shown"]) for r in rows); print(f"{Path(p).stem}: {len(rows)} questions, {late} degraded, second round on {sum(len(r['rounds']) > 1 for r in rows)}; the product showed what the rule gives for {same}")
        groups = {"": rows, **({k: [r for r in rows if r["store"].startswith(k)] for k in ("zh", "en")} if rows[0]["store"][:2] in ("zh", "en") else {})}
        for k, some in groups.items():
            a, b = ([(bool(set(got) & (g := set(r["yes"] or ()))), bool(g) and g <= set(got), len(set(got) - g)) for r, got in ((r, r["shown"] if rule is new else lay(r, rule)) for r in some)] for rule in (new, now)); by = {}
            for r, x, y in zip(some, a, b): by.setdefault(r["store"], []).append(x[2] - y[2])
            d = np.array([sum(v) for v in by.values()]); boot = np.sort(d[np.random.default_rng(0).integers(0, len(d), (4000, len(d)))].sum(1)); was = sum(y[2] for y in b)
            flips = [f"{sum(y[i] for y in b)} +{(w := sum(x[i] and not y[i] for x, y in zip(a, b)))} -{(l := sum(y[i] and not x[i] for x, y in zip(a, b)))} (p {tighten.sign(w, l):.2f})" for i in (0, 1)]
            print(f"  {k or 'all':4s} {len(some)} questions, {sum(bool(r['yes']) for r in some)} with evidence | hit {flips[0]} | all of it {flips[1]} | other facts {was} {d.sum():+d} = {d.sum() / was:+.1%} (95% {boot[100]:+d} to {boot[-101]:+d})")


if __name__ == "__main__": dict(run=run, report=report)[sys.argv[1]](*sys.argv[2:])
