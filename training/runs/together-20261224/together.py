"""Every message of joined.py's sets once through the product of one source tree: run it for main and for the branches put together, then compare the two.
    python together.py run <sets.json of joined.py> <src dir> <bge-m3 dir> <instinct-2b dir> <adapter.safetensors> <out.jsonl> <set> [messages a session]
    python together.py report <dir of main's> <dir of the other's> <set> ...        counts only
    python together.py turns <dir of main's> <dir of the other's> <set> ...         the same for sessions of several messages, where a fact is not given twice
"far": what judged_recall.FAR_BEHIND left out of the whole message's facts; a sentence, or two in a row, may bring one of them back."""
import json, os, random, statistics, sys, tempfile, threading, time
from contextlib import closing
from datetime import date
from pathlib import Path


def run(sets, src, bge, base, adapter, out, which, turns="1"):
    work = Path(tempfile.mkdtemp())
    os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                      SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
    sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
    import managed_server as server
    server.load_model(); server.load_judge(); assert server.STATE["judge"] and server.STATE["one_pass"]
    from agents_memory_ledger import config, core, sidecar, when
    from agents_memory_ledger.core import Memory
    from agents_memory_ledger.engine.semantic import judged_recall
    assert Path(core.__file__).is_relative_to(Path(src).resolve()) or Path(core.__file__).is_relative_to(src), core.__file__
    day, dated, decide, far = [None], when.dated, judged_recall.decide, []; core.when.dated = lambda text: dated(text, day[0]); rule = getattr(judged_recall, "FAR_BEHIND", None)

    def decided(*a, **k):
        kept = decide(*a, **k)
        if rule:
            judged_recall.FAR_BEHIND = {}
            try: far[:] = [i for i in decide(*a, **k)[0] if i not in kept[0]]
            finally: judged_recall.FAR_BEHIND = rule
        return kept
    judged_recall.decide = decided; start, asked = time.time(), 0; done = {json.loads(l)["id"] for l in Path(out).read_text(encoding="utf-8").splitlines()} if Path(out).exists() else set()
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http, open(out, "a", encoding="utf-8", newline="\n") as log:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        for store in json.loads(Path(sets).read_text(encoding="utf-8"))[which]:
            todo = [m for m in store["messages"] if m["id"] not in done]
            if not todo: continue
            with tempfile.TemporaryDirectory(prefix="both-") as tmp:
                root = Path(tmp); s = config.engine_settings(config.load(root, {})); s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=60000)
                with closing(Memory(root, s, mapped_facts=False)) as mem:
                    sys.modules[type(mem.provider).__mro__[1].__module__]._JUDGE_TIMEOUT = 60.0
                    server.DB = Path(mem.provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}
                    for name, (title, text, *keywords) in store["facts"].items():
                        a = mem.call("fact_store", dict(action="add", title=title, content=text, keywords=(keywords or [[]])[0], origin="said"))
                        if a.get("status") == "added": names[a["fact_id"]] = name
                    server.sync()
                    for n, m in enumerate(todo):
                        day[0] = date.fromisoformat(m["today"]) if m.get("today") else None; far.clear(); t = time.perf_counter(); got = mem.recall(m["text"], agent="bench", session_id=str(m["id"] if turns == "1" else n // int(turns)), source="person"); ms = round((time.perf_counter() - t) * 1000, 1)
                        asked += 1; log.write(json.dumps(dict(id=m["id"], session=f"{store['store']}/{n // int(turns)}", store=store["store"], kind=m.get("kind", ""), yes=m["right"], unsure=m.get("unsure", []), given=[names[i] for i in got["fact_ids"]], far=[names[i] for i in far], ms=ms, degraded=(got.get("degraded_reason") or "yes") if got["degraded"] else "")) + "\n")
                    log.flush()
            print(which, store["store"], len(names), "facts |", asked, "messages |", round(time.time() - start), "s", flush=True)
        http.shutdown()
    os._exit(0)


def interval(d, groups, n=2000):
    by = {}
    for x, g in zip(d, groups): by[g] = by.get(g, 0) + x
    v = list(by.values()); rng = random.Random(0); s = sorted(sum(rng.choices(v, k=len(v))) for _ in range(n)); return f"({s[n // 40]:+d} to {s[-n // 40 - 1]:+d})"


def report(before, after, *sets):
    load = lambda d, name: {r["id"]: r for r in map(json.loads, Path(d, f"{name}.jsonl").read_text(encoding="utf-8").splitlines())}
    for name in sets:
        a, b = load(before, name), load(after, name); both = [(a[i], b[i]) for i in a if i in b and not a[i]["degraded"] and not b[i]["degraded"]]
        group = [(r["id"].split("/")[0] if name == "gpt" else r["id"].rsplit("/", 1)[0] if "/" in r["id"] and not r["id"][0].isdigit() else r["id"]) for r, _ in both]
        tell = lambda r: (len(set(r["given"]) & set(r["yes"])), len(set(r["given"]) - set(r["yes"]) - set(r["unsure"])), int(bool(set(r["given"]) & set(r["yes"]))))
        x, y = [tell(r) for r, _ in both], [tell(r) for _, r in both]; d = [[q[i] - p[i] for p, q in zip(x, y)] for i in range(3)]; back = [(f, r) for _, r in both for f in set(r["given"]) & set(r["far"])]
        print(f"{name}: {len(both)} of {len(a)} messages in {len(set(group))} groups, {sum(len(r['yes']) for r, _ in both)} facts needed | right {sum(p[0] for p in x)} -> {sum(q[0] for q in y)} ({sum(d[0]):+d}, {interval(d[0], group)[1:-1]}) | wrong {sum(p[1] for p in x)} -> {sum(q[1] for q in y)} ({sum(d[1]):+d}, {interval(d[1], group)[1:-1]})"
              f" | messages with a right one {sum(p[2] for p in x)} -> {sum(q[2] for q in y)} | far behind: {sum(len(r['far']) for _, r in both)} left out, {len(back)} of them back, {sum(f in r['yes'] for f, r in back)} right")


def turns(before, after, *sets):
    """By session: the needed facts it was given at least once, and every fact a message was given that it does not need."""
    for name in sets:
        a, b = ([json.loads(l) for l in Path(d, f"{name}.jsonl").read_text(encoding="utf-8").splitlines()] for d in (before, after)); assert [r["id"] for r in a] == [r["id"] for r in b]; tell = []
        for rows in (a, b):
            by = {}
            for r in rows: s = by.setdefault(r["session"], [set(), set(), 0, 0]); s[0] |= set(r["yes"]); s[1] |= set(r["given"]); wrong = set(r["given"]) - set(r["yes"]) - set(r["unsure"]); s[2] += len(wrong); s[3] += bool(wrong and not set(r["given"]) & set(r["yes"]))
            tell.append({k: (len(s[0]), len(s[0] & s[1]), s[2], s[3]) for k, s in by.items()})
        x, y = tell; d = [[y[k][i] - x[k][i] for k in x] for i in (1, 2, 3)]; total = lambda z, i: sum(v[i] for v in z.values())
        print(f"{name}: {len(a)} messages in {len(x)} sessions, {total(x, 0)} facts needed | given at least once {total(x, 1)} -> {total(y, 1)} ({sum(d[0]):+d}, {interval(d[0], list(x))[1:-1]}) | wrong {total(x, 2)} -> {total(y, 2)} ({sum(d[1]):+d}, {interval(d[1], list(x))[1:-1]}) | messages given only wrong ones {total(x, 3)} -> {total(y, 3)} ({sum(d[2]):+d}, {interval(d[2], list(x))[1:-1]}) | degraded {sum(bool(r['degraded']) for r in a + b)}")


if __name__ == "__main__": dict(run=run, report=report, turns=turns)[sys.argv[1]](*sys.argv[2:])
