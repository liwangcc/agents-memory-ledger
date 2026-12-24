"""WSL. What the product would have the judge read, recorded once, so that every adapter and threshold is tried offline.
    record.py dev <keeper dir>    the 75 held-out groups among 400 facts of gpt-2, alone and in the held-out shells
    record.py old <keeper dir>    R-A1 and R-A2 (used, other writers), each question in its own store, alone and in one held-out shell
Retrieval, the base's checks and the cut into pieces are the product's; only the judge is left out, and ten pairs of pieces are
kept where the product reads five. -> work/reads-<set>.json; read.py scores the pairs, pick.py counts. Prints counts only."""
import json, os, random, sys, tempfile, threading, time
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
H = Path(__file__).resolve().parent; ROOT = H.parents[2]; N = ROOT / "training/runs/prompt-noise-20261221"; NEW = ROOT / "training/recall/new-20261218"
sys.path[:0] = [str(ROOT / "src"), str(N), str(N / "work/comma"), str(ROOT / "training/runs/sidecar-20261220"), str(ROOT / "training/recall/pairs-20261222"), str(ROOT / "training/recall")]
KEEP = 10
def dressed(ident, text, shells, kinds):
    """The question alone and once in a shell of each kind, half of them typed with nothing but commas."""
    import comma, run
    rng = random.Random(ident); out = [("clean", text)]
    for k in kinds:
        f = rng.choice([f for kind, f in shells if kind == k]); m = run.fill(f, text); out.append((k, comma.commas(m) if rng.random() < .5 else m))
    return out
def suites(which, keeper):
    """[(facts {name: (title, text, keywords)}, [(id, right facts, unsure facts, kind, message)])], one store each."""
    import build
    shells = build.shells()["dev"]
    if which == "dev":
        rows = [json.loads(l) for l in (H / "work/dev.jsonl").read_text(encoding="utf-8").splitlines()]; facts, asked = {}, {}
        for r in rows:
            if r["form"] != "alone": continue
            f = build.FITS[r["ask"]] if r["y"] else 3 - build.FITS[r["ask"]]; facts[f"{r['group']}/fact{f}"] = (f"{r['group']} fact{f}", r["doc"], [])
            if r["y"]: asked[r["group"], r["ask"]] = r["q"], f"{r['group']}/fact{f}"
        for r in map(json.loads, filter(str.strip, (NEW / "gpt-2.jsonl").read_text(encoding="utf-8-sig").splitlines())): facts[f"gpt-2/{r['id']}"] = (f"gpt-2 {r['id']}", r["fact"], [])
        yield facts, [(f"{g}/{q}", [f], [], k, m) for (g, q), (text, f) in asked.items() for k, m in dressed(f"{g}/{q}", text, shells[build.lang(text)], build.KINDS)]
    else:
        for n in (1, 2):
            for at, w in enumerate(json.loads((Path(keeper) / f"recall-acceptance-{n}/R-A{n}.json").read_text(encoding="utf-8"))["workspaces"]):
                yield {f["id"]: (f["title"], f["content"], f["keywords"]) for f in w["facts"]}, [(f"R-A{n}/{at}/{q['id']}", q.get("yes") or [], q.get("unsure") or [], k, m) for q in w["queries"]
                    for k, m in dressed(f"R-A{n}/{q['id']}", q["text"], shells[build.lang(q["text"])], [random.Random(q["id"]).choice(build.KINDS)])]
def main(which, keeper):
    assert which in ("dev", "old"); import bench
    tick = time.time(); server = bench.load_server("int8", Path(tempfile.mkdtemp()))
    from agents_memory_ledger import config, sidecar
    from agents_memory_ledger.core import Memory
    from agents_memory_ledger.engine.semantic import judged_recall, pieces
    server._judge_whole = lambda texts: [-9.0] * len(texts); out, texts, refused = [], {}, 0
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        for facts, asked in suites(which, keeper):
            with tempfile.TemporaryDirectory(prefix="push-") as tmp:
                root = Path(tmp); s = config.engine_settings(config.load(root, {})); s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=20000, semantic_two_hop=False)
                with closing(Memory(root, s, mapped_facts=False)) as mem:
                    server.DB = Path(mem.provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}
                    for name, (title, text, keywords) in facts.items():
                        a = mem.call("fact_store", dict(action="add", title=title, content=text, keywords=keywords, origin="said"))
                        if a.get("status") == "added": names[a["fact_id"]] = name
                        else: refused += 1
                    docs = {names[f["fact_id"]]: server.judge_doc(f["content"], f["tags"]) for f in server.sync()[0]}; seen = {}
                    def on_push(rows, base, words, ask, tau, cap, addable, *a, **k):
                        seen["whole"] = dict(ask=ask, tau=tau, cap=cap, base=[names[i] for i in base], words=[names[i] for i in words if i in names], facts=[dict(f=names[f["fact_id"]], cos=f.get("cos"), rank=f.get("rank"), ok=f["fact_id"] in base or bool(addable(f["fact_id"]))) for f in rows if "strict" in f])
                        return [], []
                    def added(provider, message, shown, fact, fits, identity, seconds, read=None):
                        cut = pieces.split(message); ask = [p for p in cut if provider._asks(p)] if len(cut) > 1 else []; seen["pieces"] = []
                        for r in provider._sidecar("/pieces", {"queries": ask, "k": KEEP, "min_trust": provider._sem_min_trust}, seconds)["facts"] if ask else []:
                            f = fact(r["fact_id"]); seen["pieces"].append(dict(q=ask[r["query"]], f=names[r["fact_id"]], rank=r["rank"], words=bool(f and provider._retriever.relevant(ask[r["query"]], [f], provider._min_coverage)), ok=bool(f and fits(ask[r["query"]], f))))
                        return []
                    with patch.object(judged_recall, "decide", on_push), patch.object(pieces, "added", added):
                        for n, (ident, yes, unsure, kind, m) in enumerate(asked):
                            seen.clear(); got = mem.recall(m, agent="bench", session_id=f"s{n}", source="person"); assert not got["degraded"], got.get("degraded_reason")
                            out.append(dict(id=ident, yes=yes, unsure=unsure, kind=kind, q=m, **seen))
                    store = len(texts); texts.update({f"{store}|{n}": t for n, t in docs.items()}); [r.update(store=store) for r in out if "store" not in r]
            print(which, len(out), "messages", round(time.time() - tick), "s", flush=True)
        http.shutdown()
    print("judged whole", sum("whole" in r for r in out), "with pieces", sum(bool(r.get("pieces")) for r in out), "facts refused", refused); (H / f"work/reads-{which}.json").write_text(json.dumps(dict(rows=out, facts=texts), ensure_ascii=False), encoding="utf-8"); os._exit(0)
if __name__ == "__main__": main(*sys.argv[1:])
