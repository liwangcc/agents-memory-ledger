"""Every message through the product, and then what the agent did first (acts.py), a tool at a time, as a host's hook tells it.

    python play_acts.py run <sets.json of play.py> <src dir> <bge-m3 dir> <instinct-2b dir> <adapter.safetensors> <out.jsonl> <set> <acts.jsonl>
    python play_acts.py report <sets.json> <set> <record> [<record of the product without>]

PLAY_ACTS, PLAY_MOST: so many lookups and facts a turn, not the product's. One line a message: {id, store, given: [facts for the message], acted: [[tool, [facts], ms], ...], ms, degraded}. Right is labelled yes or ctx, wrong no."""
import json, os, sys, tempfile, threading, time
from contextlib import closing
from datetime import date
from pathlib import Path


def calls(row): text = row["text"]; return json.loads(text[text.index("{"):text.rindex("}") + 1])["calls"]


def run(sets, src, bge, base, adapter, out, which, acts):
    work = Path(tempfile.mkdtemp())
    os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                      SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
    sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
    import managed_server as server
    server.load_model(); server.load_judge(); assert server.STATE["judge"] and server.STATE["one_pass"]
    from agents_memory_ledger import client, config, core, sidecar, when
    from agents_memory_ledger.core import Memory
    did = {r["id"]: calls(r) for r in map(json.loads, Path(acts).read_text(encoding="utf-8").splitlines())}
    day, dated = [None], when.dated; core.when.dated = lambda text: dated(text, day[0]); start, asked = time.time(), 0
    done = {json.loads(l)["id"] for l in Path(out).read_text(encoding="utf-8").splitlines()} if Path(out).exists() else set()
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http, open(out, "a", encoding="utf-8", newline="\n") as log:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        for store in json.loads(Path(sets).read_text(encoding="utf-8"))[which]:
            todo = [m for m in store["messages"] if m["id"] not in done and m["id"] in did]
            if not todo: continue
            with tempfile.TemporaryDirectory(prefix="acts-") as tmp:
                root = Path(tmp); s = config.engine_settings(config.load(root, {})); s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=60000)
                with closing(Memory(root, s, mapped_facts=False)) as mem:
                    sys.modules[type(mem.provider).__mro__[1].__module__]._JUDGE_TIMEOUT = 60.0; mem._engine.acting.SECONDS = 60.0; mem.acting._acts, mem.acting._most = int(os.environ.get("PLAY_ACTS", mem.acting._acts)), int(os.environ.get("PLAY_MOST", mem.acting._most))
                    server.DB = Path(mem.provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}
                    for name, (title, text, keywords) in store["facts"].items():
                        a = mem.call("fact_store", dict(action="add", title=title, content=text, keywords=keywords, origin="said"))
                        if a.get("status") == "added": names[a["fact_id"]] = name
                    server.sync()
                    for m in todo:
                        day[0] = date.fromisoformat(m["today"]) if m.get("today") else None; mem.provider._judge_slow = mem.provider._no_act = 0.0; session = m.get("session") or m["id"]
                        t = time.perf_counter(); got = mem.recall(m["text"], agent="bench", session_id=session, source="person", before=m["before"]); ms, acted = round((time.perf_counter() - t) * 1000, 1), []
                        for c in did[m["id"]]:
                            t = time.perf_counter(); given = c["input"] if isinstance(c["input"], dict) else {"command" if c["tool"] == "run" else "input": c["input"]}; did_it = client.doing(c["tool"], given)  # a dict: as the host's tool takes it
                            more = mem.while_acting(did_it, agent="bench", session_id=session, changes=bool(client.wrote(c["tool"], given, "/work")) or c["tool"] in ("edit_file", "write_file")) if did_it else dict(fact_ids=[]); acted.append([c["tool"], [names[i] for i in more["fact_ids"]], round((time.perf_counter() - t) * 1000, 1)])
                        asked += 1; log.write(json.dumps(dict(id=m["id"], store=store["store"], given=[names[i] for i in got["fact_ids"]], acted=acted, ms=ms, degraded=(got.get("degraded_reason") or "yes") if got["degraded"] else "")) + "\n")
                    log.flush()
            print(which, store["store"], len(names), "facts |", asked, "messages |", round(time.time() - start), "s", flush=True)
        http.shutdown()
    os._exit(0)


def report(sets, name, record, without=None):
    from rules import interval, load, tell
    ms = {m["id"]: m for s in json.loads(Path(sets).read_text(encoding="utf-8"))[name] for m in s["messages"] if not m.get("skip")}; r, was = load(record), load(without) if without else {}; ids = [i for i in ms if i in r and (not was or i in was)]; g = [ms[i].get("session") or ms[i].get("group") or i for i in ids]
    alone, both = [tell(ms[i], r[i]["given"]) for i in ids], [tell(ms[i], {*r[i]["given"], *(f for _, some, _ in r[i]["acted"] for f in some)}) for i in ids]
    print(f"{name}: {len(ids)} messages, {sum(bool(r[i]['acted']) for i in ids)} with acts; needed {sum(len(ms[i]['right']) for i in ids)}; degraded {sum(bool(r[i]['degraded']) for i in ids)}")
    if was: t = [tell(ms[i], was[i]["given"]) for i in ids]; print(f"  before: right {sum(x[0] for x in t)}, wrong {sum(x[1] for x in t)}, not known {sum(x[2] for x in t)}; the message given the same now: {sum(set(was[i]['given']) == set(r[i]['given']) for i in ids)}")
    cell = lambda k: f"{sum(x[k] for x in alone)} -> {sum(x[k] for x in both)} {interval([b[k] - a[k] for a, b in zip(alone, both)], g)}"
    print(f"  with the acts: right {cell(0)}, wrong {cell(1)}, not known {cell(2)}"); took = sorted(x[2] for i in ids for x in r[i]["acted"][:3] if x[2] > 1)
    for k in range(3): some = [f for i in ids if len(r[i]["acted"]) > k for f in [(i, f) for f in r[i]["acted"][k][1]]]; print(f"    act {k + 1}: {len(some)} facts, {sum(f in ms[i]['right'] for i, f in some)} right")
    if took: print(f"  a lookup: median {took[len(took) // 2]:.0f} ms, one in ten over {took[int(len(took) * .9)]:.0f} ms")


if __name__ == "__main__": dict(run=run, report=report)[sys.argv[1]](*sys.argv[2:])
