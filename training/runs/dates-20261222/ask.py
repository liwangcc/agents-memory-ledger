"""WSL, INT8, the product's whole path. The questions of groups.jsonl as typed and with their dates worked out, one store of every
fact, each group on its own day.   ask.py run [<adapter> <whole cut> <sentence cut> <pairs>]   |   ask.py report [<adapter's name>]
-> work/asked.jsonl, a line a question, goes on where it stopped. report: the lines of PLAN.md, counts only."""
import hashlib, json, os, random, sys, tempfile, threading, time
from contextlib import closing
from datetime import date
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[2]; OUT = H / "work/asked.jsonl"; FACTS = ("right", "other", "same_day")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "training/runs/sidecar-20261220")]
def groups():
    rows = [json.loads(l) for l in (H / "groups.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    assert [r["id"] for r in rows] == [f"A{n:03}" for n in range(1, 101)] + [f"B{n:03}" for n in range(1, 41)]
    for r in rows: assert set(r) == {"id", "lang", "today", "q", "right", "other"} | ({"same_day"} if r["id"][0] == "A" else set()) and all(r.values()), r["id"]; date.fromisoformat(r["today"])
    return rows
def run(path=None, whole=None, piece=None, pairs=None):
    import bench
    from safetensors.torch import load_file
    rows = groups(); server = bench.load_server("int8", Path(tempfile.mkdtemp())); model = server.STATE["judge"][1]
    from agents_memory_ledger import config, core, sidecar, when
    from agents_memory_ledger.core import Memory
    from agents_memory_ledger.engine.semantic import judged_recall, pieces
    name = "shipped"
    if path:
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest(); name = digest[:12]; server.STATE["judge_adapter_sha256"] = digest; w = load_file(path); pieces.PAIRS = int(pairs)
        judged_recall._SHOW["instinct-2b-int8", digest], pieces.CUT["instinct-2b-int8", digest] = float(whole), float(piece)
        for i, projection in enumerate(model.recall_projections):
            key = f"model.layers.{i // 3}.mlp.{('gate_proj', 'up_proj', 'down_proj')[i % 3]}"; projection.a.copy_(w[f"{key}.lora_A.weight"].to(projection.a)); projection.b.copy_(w[f"{key}.lora_B.weight"].to(projection.b))
    OUT.parent.mkdir(exist_ok=True); done = {(r["judge"], r["way"], r["id"]) for r in map(json.loads, OUT.read_text(encoding="utf-8").splitlines())} if OUT.exists() else set()
    dated, day = when.dated, [None]; core.when.dated = lambda text: dated(text, day[0]) if day[0] else text
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http, tempfile.TemporaryDirectory(prefix="dates-") as tmp, OUT.open("a", encoding="utf-8", newline="\n") as log:
        threading.Thread(target=http.serve_forever, daemon=True).start(); root = Path(tmp); s = config.engine_settings(config.load(root, {}))
        s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=20000)
        with closing(Memory(root, s, mapped_facts=False)) as mem:
            server.DB = Path(mem.provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names, refused = {}, 0
            for r in rows:
                for f in FACTS:
                    if f not in r: continue
                    a = mem.call("fact_store", dict(action="add", title=f"{r['id']} {f}", content=r[f], keywords=[], origin="said"))
                    if a.get("status") == "added": names[a["fact_id"]] = f"{r['id']}/{f}"
                    else: refused += 1
            server.sync(); print(len(names), "facts, refused", refused, flush=True); mem.recall("warm up the judge", agent="bench", session_id="warm", source="person")
            for way in ("typed", "dated"):
                t = time.time()
                for r in rows:
                    if (name, way, r["id"]) in done: continue
                    day[0] = date.fromisoformat(r["today"]) if way == "dated" else None
                    got = mem.recall(r["q"], agent="bench", session_id=f"{way}/{r['id']}", source="person"); assert not got["degraded"], got.get("degraded_reason")
                    log.write(json.dumps(dict(judge=name, way=way, id=r["id"], changed=way == "dated" and dated(r["q"], day[0]) != r["q"], shown=[names[i] for i in got["fact_ids"]])) + "\n"); log.flush()
                print(name, way, round(time.time() - t), "s", flush=True)
        http.shutdown()
    print("finished", flush=True); os._exit(0)
def report(name="shipped"):
    got = {(r["way"], r["id"]): r for r in map(json.loads, OUT.read_text(encoding="utf-8").splitlines()) if r["judge"] == name}; ids = {k: [r["id"] for r in groups() if r["id"][0] == k] for k in "AB"}; assert len(got) == 280
    n = lambda way, i, *f: sum(f"{i}/{x}" in got[way, i]["shown"] for x in f); far = lambda way, i: sum(not x.startswith(i) for x in got[way, i]["shown"]); both = lambda count, some, *f: [sum(count(way, i, *f) for i in some) for way in ("typed", "dated")]
    A, B = ids["A"], ids["B"]; d = [n("dated", i, "right") - n("typed", i, "right") for i in A]; rng = random.Random(0); draws = sorted(sum(rng.choices(d, k=len(d))) for _ in range(10000)); low, high = draws[250], draws[-251]
    a, wrong, near, same, b, bo, f = both(n, A, "right"), both(n, A, "other", "same_day"), both(n, A, "other"), both(n, A, "same_day"), both(n, B, "right"), both(n, B, "other"), both(far, A + B)
    print(name, "| messages changed:", sum(got["dated", i]["changed"] for i in A), "of 100 A,", sum(got["dated", i]["changed"] for i in B), "of 40 B")
    print(f"1 A right {a[0]} -> {a[1]} of 100, 95% ({low}, {high}), gained {sum(x > 0 for x in d)}, lost {sum(x < 0 for x in d)}:", "PASS" if low > 0 else "FAIL"); print(f"2 A wrong {wrong[0]} -> {wrong[1]} (other day {near[0]} -> {near[1]}, same day {same[0]} -> {same[1]}):", "PASS" if wrong[1] <= wrong[0] + 3 else "FAIL")
    print(f"3 B right {b[0]} -> {b[1]} of 40, other {bo[0]} -> {bo[1]}:", "PASS" if b[1] >= b[0] - 1 and bo[1] <= bo[0] + 2 else "FAIL"); print(f"4 other groups' facts {f[0]} -> {f[1]}:", "PASS" if f[1] <= f[0] * 1.1 else "FAIL")
if __name__ == "__main__": {"run": run, "report": report}[sys.argv[1]](*sys.argv[2:])
