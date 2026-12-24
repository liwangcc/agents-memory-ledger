"""The conversations through the product, summed up by their host after message 2, 3 or 4: what the agent has in hand afterwards.

    python play_compact.py run <sets.json of play.py> <src dir> <bge-m3 dir> <instinct-2b dir> <adapter.safetensors> <out.jsonl> <set> <acts.jsonl of acts.py>
    python play_compact.py report <sets.json> <set> <play_acts' record of the same, never summed up> <name of summary.py's judged summaries> <out.jsonl> [<out.jsonl> ...]

PLAY_AGAIN=0: what was given may only come again with a message, nothing at once. A scene is played from its start for each cut. One line a cut:
{id: scene|k, store, again: [facts given at the cut], ms, after: [[message id, [facts]], ...]}. The service is not told of a compaction today: "now" is the
record without one, less what the summary did not keep."""
import json, os, sys, tempfile, threading, time
from contextlib import closing
from datetime import date
from pathlib import Path

from summary import WORK, cut, given, load, obj, scenes


def run(sets, src, bge, base, adapter, out, which, acts):
    work = Path(tempfile.mkdtemp())
    os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                      SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
    sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
    import managed_server as server
    server.load_model(); server.load_judge(); assert server.STATE["judge"] and server.STATE["one_pass"]
    from agents_memory_ledger import client, config, core, sidecar, when
    from agents_memory_ledger.core import Memory
    did = {i: obj(r["text"])["calls"] for i, r in load(acts).items()}; core._AGAIN = int(os.environ.get("PLAY_AGAIN", core._AGAIN))
    day, dated = [None], when.dated; core.when.dated = lambda text: dated(text, day[0]); start = time.time()
    done = {json.loads(l)["id"] for l in Path(out).read_text(encoding="utf-8").splitlines()} if Path(out).exists() else set(); by = {}
    for s, ms in scenes(sets, which): by.setdefault(s["store"], (s, []))[1].append(ms)
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http, open(out, "a", encoding="utf-8", newline="\n") as log:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        for store, talks in by.values():
            with tempfile.TemporaryDirectory(prefix="acts-") as tmp:
                root = Path(tmp); s = config.engine_settings(config.load(root, {})); s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=60000)
                with closing(Memory(root, s, mapped_facts=False)) as mem:
                    sys.modules[type(mem.provider).__mro__[1].__module__]._JUDGE_TIMEOUT = 60.0; mem._engine.acting.SECONDS = 60.0
                    server.DB = Path(mem.provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}
                    for name, (title, text, keywords) in store["facts"].items():
                        a = mem.call("fact_store", dict(action="add", title=title, content=text, keywords=keywords, origin="said"))
                        if a.get("status") == "added": names[a["fact_id"]] = name
                    server.sync()
                    for ms in talks:
                        for k in cut(ms):
                            if (session := f"{ms[0]['session']}|{k}") in done: continue
                            again, took, after = [], 0, []
                            for n, m in enumerate(ms):
                                if n == k: t = time.perf_counter(); again = [names[i] for i in mem.compacted(agent="bench", session_id=session)["fact_ids"]]; took = round((time.perf_counter() - t) * 1000, 1)
                                day[0] = date.fromisoformat(m["today"]) if m.get("today") else None; mem.provider._judge_slow = mem.provider._no_act = 0.0
                                got = list(mem.recall(m["text"], agent="bench", session_id=session, source="person", before=m["before"])["fact_ids"])
                                for c in did.get(m["id"], []):
                                    way = c["input"] if isinstance(c["input"], dict) else {"command" if c["tool"] == "run" else "input": c["input"]}
                                    if act := client.doing(c["tool"], way): got += mem.while_acting(act, agent="bench", session_id=session, changes=bool(client.wrote(c["tool"], way, "/work")) or c["tool"] in ("edit_file", "write_file"))["fact_ids"]
                                if n >= k: after.append([m["id"], [names[i] for i in got]])
                            log.write(json.dumps(dict(id=session, store=store["store"], again=again, ms=took, after=after)) + "\n"); log.flush()
            print(which, store["store"], len(names), "facts |", round(time.time() - start), "s", flush=True)
        http.shutdown()
    os._exit(0)


def interval(rows):
    """95% of a sum over scenes drawn again: rows of (scene, difference)."""
    import random
    by = {}
    for scene, d in rows: by[scene] = by.get(scene, 0) + d
    keys, rng = list(by), random.Random(5); sums = sorted(sum(by[rng.choice(keys)] for _ in keys) for _ in range(2000)); return f"({sums[50]:+d} to {sums[1949]:+d})"


def report(sets, name, record, summaries, *outs):
    """Needs after the cut with the fact in hand, and what else the agent was given again or anew that nothing after the cut needs."""
    import random
    rec, said, played = load(record), {i: obj(r["text"])["verdicts"] for i, r in load(WORK / f"sum-{summaries}-judged.jsonl").items()}, {Path(o).stem: load(o) for o in outs}; rows = {}
    for s, ms in scenes(sets, name):
        for k in cut(ms):
            i = f"{ms[0]['session']}|{k}"
            if any(i not in p for p in played.values()): continue
            before = list(dict.fromkeys(f for m in ms[:k] for f in given(rec[m["id"]]))); random.Random(7).shuffle(before); v = said.get(i, {})
            if before and not v: continue
            kept = {f for n, f in enumerate(before) if v.get(chr(65 + n)) == "yes"}; half = {f for n, f in enumerate(before) if v.get(chr(65 + n)) == "part"}; later = {f for m in ms[k:] for f in m["right"]}
            ways = {"no compaction": ([], [[m["id"], given(rec[m["id"]])] for m in ms[k:]], set(before)), "now": ([], [[m["id"], given(rec[m["id"]])] for m in ms[k:]], kept), "now, half a fact counted": ([], [[m["id"], given(rec[m["id"]])] for m in ms[k:]], kept | half)}
            ways |= {n: (p[i]["again"], p[i]["after"], kept) for n, p in played.items()}
            for way, (again, after, have) in ways.items():
                have, hits, came = set(have) | set(again), 0, dict(after)
                for m in ms[k:]: have |= set(came[m["id"]]); hits += sum(f in have for f in m["right"])
                extra = {*again, *(f for fs in came.values() for f in fs)} - later
                rows.setdefault(way, []).append((ms[0]["session"], hits, len(extra), len(again), len(set(again) & later)))
    needs = sum(len(m["right"]) for s, ms in scenes(sets, name) for k in cut(ms) if any(x[0] == ms[0]["session"] for x in rows["now"]) for m in ms[k:])
    print(f"{name}: {len(rows['now'])} compactions, {needs} needs after them")
    for way, some in rows.items(): print(f"  {way:26s} in hand {sum(x[1] for x in some)} {interval([(a[0], a[1] - b[1]) for a, b in zip(some, rows['now'])])}, given and not needed after {sum(x[2] for x in some)} {interval([(a[0], a[2] - b[2]) for a, b in zip(some, rows['now'])])}, given again at once {sum(x[3] for x in some)}, of them needed later {sum(x[4] for x in some)}")


if __name__ == "__main__": dict(run=run, report=report)[sys.argv[1]](*sys.argv[2:])
