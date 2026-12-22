"""WSL, INT8, the product's whole path. Two adapters over the same questions: alone, and in shells with and without marks.
    accept.py <old|final> <keeper dir> <candidate adapter> <whole cut> <piece cut> <pairs>
old: R-A1 and R-A2 in held-out shells, a rehearsal. final: R-A3 and R-A4 in shells-accept.json, once (PLAN.md).
-> work/accept-<set>.jsonl, a line a message, goes on where it stopped with the same candidate; verdict.py counts. Prints counts only."""
import hashlib, json, os, random, sys, tempfile, threading, time
from contextlib import closing
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[2]; N = ROOT / "training/runs/prompt-noise-20261221"
sys.path[:0] = [str(ROOT / "src"), str(N), str(N / "work/comma"), str(ROOT / "training/runs/sidecar-20261220"), str(ROOT / "training/recall/pairs-20261222"), str(ROOT / "training/recall")]
def messages(which, keeper):
    """[(store, facts, [(id, form, message)])]: a question wears the same three shells for both adapters."""
    import build, comma, run
    if which == "old": shells = build.shells()["dev"]
    else: shells = {l: [(k, f) for k, v in x.items() for f in v] for l, x in json.loads((H / "shells-accept.json").read_text(encoding="utf-8")).items()}
    for n in (1, 2) if which == "old" else (3, 4):
        for w in json.loads((Path(keeper) / f"recall-acceptance-{n}/R-A{n}.json").read_text(encoding="utf-8"))["workspaces"]:
            asked = []
            for q in w["queries"]:
                rng = random.Random(f"{n}/{q['id']}"); ident = f"R-A{n}/{w['workspace']}/{q['id']}"; asked.append((ident, "alone", q["text"]))
                for k in build.KINDS: m = run.fill(rng.choice([f for kind, f in shells[build.lang(q["text"])] if kind == k]), q["text"]); asked += [(ident, k, m), (ident, k + ", commas", comma.commas(m))]
            yield f"R-A{n}/{w['workspace']}", w["facts"], asked
def main(which, keeper, path, whole, piece, k):
    assert which in ("old", "final"); import bench
    from safetensors.torch import load_file
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); arms = [("shipped", bench.ADAPTER, None, None, None), (sha(path)[:12], Path(path), float(whole), float(piece), int(k))]
    out = H / f"work/accept-{which}.jsonl"; done = {(r["arm"], r["id"], r["form"]) for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())} if out.exists() else set()
    head = H / f"work/accept-{which}.json"; plan = dict(candidate=sha(path), whole=float(whole), piece=float(piece), pairs=int(k)); assert not head.exists() or json.loads(head.read_text()) == plan, "this set has been run with another candidate"; head.write_text(json.dumps(plan))
    tick = time.time(); server = bench.load_server("int8", Path(tempfile.mkdtemp())); model = server.STATE["judge"][1]
    from agents_memory_ledger import config, sidecar
    from agents_memory_ledger.core import Memory
    from agents_memory_ledger.engine.semantic import judged_recall, pieces
    today = pieces.PAIRS; stores = list(messages(which, keeper)); total = 2 * sum(len(a) for *_, a in stores); n = len(done)
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http, out.open("a", encoding="utf-8", newline="\n") as log:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        for arm, file, w_cut, p_cut, pairs in arms:
            w = load_file(str(file)); digest = sha(file); server.STATE["judge_adapter_sha256"] = digest; pieces.PAIRS = pairs or today
            for i, projection in enumerate(model.recall_projections):
                key = f"model.layers.{i // 3}.mlp.{('gate_proj', 'up_proj', 'down_proj')[i % 3]}"; projection.a.copy_(w[f"{key}.lora_A.weight"].to(projection.a)); projection.b.copy_(w[f"{key}.lora_B.weight"].to(projection.b))
            if w_cut is not None: judged_recall._SHOW["instinct-2b-int8", digest], pieces.CUT["instinct-2b-int8", digest] = w_cut, p_cut
            for store, facts, asked in stores:
                if all((arm, i, form) in done for i, form, _ in asked): continue
                with tempfile.TemporaryDirectory(prefix="accept-") as tmp:
                    root = Path(tmp); s = config.engine_settings(config.load(root, {})); s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=20000)
                    with closing(Memory(root, s, mapped_facts=False)) as mem:
                        server.DB = Path(mem.provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}
                        for f in facts:
                            a = mem.call("fact_store", dict(action="add", title=f["title"], content=f["content"], keywords=f["keywords"], origin="said")); assert a.get("status") == "added", (store, f["id"], a.get("status")); names[a["fact_id"]] = f["id"]
                        server.sync(); mem.recall("warm up the judge", agent="bench", session_id="warm", source="person")
                        for i, form, m in asked:
                            if (arm, i, form) in done: continue
                            t = time.perf_counter(); got = mem.recall(m, agent="bench", session_id=f"{i}/{form}", source="person"); assert not got["degraded"], got.get("degraded_reason")
                            log.write(json.dumps(dict(arm=arm, id=i, form=form, shown=[names[x] for x in got["fact_ids"]], ms=round((time.perf_counter() - t) * 1000))) + "\n"); n += 1
                        log.flush(); print(arm, store, f"{n}/{total}", round(time.time() - tick), "s", flush=True)
        http.shutdown()
    print("finished", flush=True); os._exit(0)
if __name__ == "__main__": main(*sys.argv[1:])
