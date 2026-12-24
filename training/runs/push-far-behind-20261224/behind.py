"""Facts read below 0 and far behind the best one: what the product gives with them and without them, both in one process, so that no rounding differs.
    python behind.py run <sets.json> <src dir> <bge-m3 dir> <instinct-2b dir> <adapter.safetensors> <out.jsonl> <set> [<out.jsonl of an earlier run>]
    python behind.py report <out.jsonl>[,<earlier run's>] ... [--stores <first> <last>]        counts only
A set is a list of stores {store, facts: {name: [title, text, [keywords]]}, messages: [[id, kind, text, right names]] or [{id, text, right, today}]}.
Every message is recalled without the rule, then once more for each pair of distances (for the closest fact, for any other) under which the first hop
gives other facts. With an earlier run only the messages are recalled whose readings there say that a pair may change something: the rest gave what they gave."""
import json, math, os, random, statistics, sys, tempfile, threading, time
from contextlib import closing
from datetime import date
from pathlib import Path

OFF, FAR = (math.inf, math.inf), ((8.0, 5.0), (8.0, 4.0))  # an earlier run had one distance for all: 3, 4, 5, 6 and 8


label = lambda far: "off" if far == OFF else f"{far[0]:g}, {far[1]:g}"


def may_change(r):
    """Whether a pair may leave a fact out, from the first hop's readings [name, strict, rank, words, in the block] of an earlier run."""
    able = [(s, rank) for _, s, rank, words, _ in r.get("read", ()) if 1 / (1 + math.exp(-(.5502 * s + .5578 * words + 2.3547 * (rank == 0) - 2.1772))) >= .095]  # judged_recall.probability; .10 gives, less for rounding
    top = max((s for s, _ in able), default=0.0); return any(s < min(0.0, top - (n if rank == 0 else o)) + .3 for s, rank in able for n, o in FAR)


def run(sets, src, bge, base, adapter, out, which, earlier=""):
    work = Path(tempfile.mkdtemp())
    os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                      SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
    sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
    import managed_server as server
    server.load_model(); server.load_judge(); assert server.STATE["judge"] and server.STATE["one_pass"]
    from agents_memory_ledger import config, core, sidecar, when
    from agents_memory_ledger.core import Memory
    from agents_memory_ledger.engine.semantic import judged_recall as rule
    judge = next(iter(rule.FAR_BEHIND)); first, rows, day, dated, plain = {}, [], [None], when.dated, rule.decide; core.when.dated = lambda text: dated(text, day[0])

    def decide(facts, block, words, *a, **k):
        now = rule.FAR_BEHIND[judge]
        if now == OFF:  # the run without the rule: what each distance would give, by the same checks at the same moment
            rows[:] = [(f["fact_id"], f["strict"], f.get("rank"), f["fact_id"] in words, f["fact_id"] in block) for f in facts if "strict" in f]
            for far in FAR: rule.FAR_BEHIND[judge] = far; first[far] = plain(facts, block, words, *a, **k)
            rule.FAR_BEHIND[judge] = now; first[now] = plain(facts, block, words, *a, **k)
        return plain(facts, block, words, *a, **k)
    rule.decide = decide; start, asked, again = time.time(), 0, 0; maybe = {r["id"] for r in map(json.loads, Path(earlier).read_text(encoding="utf-8").splitlines()) if may_change(r)} if earlier else None; done = {json.loads(l)["id"] for l in Path(out).read_text(encoding="utf-8").splitlines()} if Path(out).exists() else set()
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http, open(out, "a", encoding="utf-8", newline="\n") as log:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        for store in json.loads(Path(sets).read_text(encoding="utf-8"))[which]:
            todo = [m if isinstance(m, dict) else dict(id=m[0], kind=m[1], text=m[2], right=m[3]) for m in store["messages"]]; todo = [m for m in todo if m["id"] not in done and (maybe is None or m["id"] in maybe)]
            if not todo: continue
            with tempfile.TemporaryDirectory(prefix="behind-") as tmp:
                root = Path(tmp); s = config.engine_settings(config.load(root, {})); s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=60000)
                with closing(Memory(root, s, mapped_facts=False)) as mem:
                    sys.modules[type(mem.provider).__mro__[1].__module__]._JUDGE_TIMEOUT = 60.0
                    server.DB = Path(mem.provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}
                    for name, (title, text, *keywords) in store["facts"].items():
                        a = mem.call("fact_store", dict(action="add", title=title, content=text, keywords=(keywords or [[]])[0], origin="said"))
                        if a.get("status") == "added": names[a["fact_id"]] = name
                    server.sync()
                    for m in todo:
                        day[0] = date.fromisoformat(m["today"]) if m.get("today") else None; first.clear(); rows.clear(); ran, row = {}, dict(id=m["id"], store=store["store"], kind=m.get("kind", ""), yes=m["right"], degraded="", given={}, ms={})
                        for far in (OFF, *FAR):
                            key = json.dumps(first[far]) if far in first else None
                            if far != OFF and (key is None or key in ran): row["given"][label(far)] = ran.get(key, row["given"][label(OFF)]); continue
                            rule.FAR_BEHIND[judge] = far; t = time.perf_counter(); got = mem.recall(m["text"], agent="bench", session_id=f"{far}/{m['id']}", source="person"); row["ms"][label(far)] = round((time.perf_counter() - t) * 1000, 1); again += far != OFF
                            row["given"][label(far)] = [names[i] for i in got["fact_ids"]]; row["degraded"] = row["degraded"] or (got.get("degraded_reason") if got["degraded"] else "")
                            if far == OFF: key = json.dumps(first[far]) if far in first else None; row["read"] = [(names[i], round(s, 4), *rest) for i, s, *rest in rows]
                            ran[key] = row["given"][label(far)]
                        asked += 1; log.write(json.dumps(row) + "\n")
                    log.flush()
            print(which, store["store"], len(names), "facts |", asked, "messages,", again, "recalled again |", round(time.time() - start), "s", flush=True)
        http.shutdown()
    os._exit(0)


def interval(d, groups, n=2000):
    by = {}
    for x, g in zip(d, groups): by[g] = by.get(g, 0) + x
    v = list(by.values()); rng = random.Random(0); s = sorted(sum(rng.choices(v, k=len(v))) for _ in range(n)); return f"({s[n // 40]:+d} to {s[-n // 40 - 1]:+d})"


def report(*args):
    stores = args[args.index("--stores") + 1:] if "--stores" in args else None; paths = args[:args.index("--stores")] if stores else args
    for p in paths:
        rows = [json.loads(l) for l in Path(p.split(",")[0]).read_text(encoding="utf-8").splitlines()]
        if "," in p:  # what was not recalled again gave the same with every pair
            again = {r["id"] for r in rows}; rows += [dict(r, given={k: r["given"]["inf"] for k in ("off", *map(label, FAR))}, ms={}) for r in map(json.loads, Path(p.split(",")[1]).read_text(encoding="utf-8").splitlines()) if r["id"] not in again]
        late = sum(bool(r["degraded"]) for r in rows); rows = [r for r in rows if not r["degraded"] and (not stores or int(stores[0]) <= int(r["store"]) <= int(stores[1]))]
        kinds = {"alone": lambda r: r["kind"] == "clean", "long": lambda r: r["kind"] != "clean"} if len({r["kind"] == "clean" for r in rows}) > 1 else {"all": lambda r: True}
        for k, keep in kinds.items():
            some = [r for r in rows if keep(r)]; tell = lambda far: [(len(set(r["given"][far]) & set(r["yes"])), len(set(r["given"][far]) - set(r["yes"])), bool(set(r["given"][far]) & set(r["yes"]))) for r in some]; base = tell("off"); g = [r["id"].split("/")[0] if k == "long" else r["id"] for r in some]
            print(f"== {Path(p.split(',')[0]).stem} {k}: {len(some)} messages ({late} degraded left out), {sum(len(r['yes']) > 1 for r in some)} need more than one fact | now right {sum(b[0] for b in base)}, wrong {sum(b[1] for b in base)}, messages with a right one {sum(b[2] for b in base)}")
            for far in map(label, FAR):
                t = tell(far); d = [[int(a[i]) - int(b[i]) for a, b in zip(t, base)] for i in range(3)]; other = [r for r in some if far in r["ms"]]
                print(f"   {far} behind: right {sum(d[0]):+d} {interval(d[0], g)}, wrong {sum(d[1]):+d} {interval(d[1], g)}, messages with a right one {sum(d[2]):+d} | other facts for {sum(set(r['given'][far]) != set(r['given']['off']) for r in some)}" + (f", {statistics.median(r['ms']['off'] for r in other):.0f} -> {statistics.median(r['ms'][far] for r in other):.0f} ms there" if other else ""))


if __name__ == "__main__": dict(run=run, report=report)[sys.argv[1]](*sys.argv[2:])
