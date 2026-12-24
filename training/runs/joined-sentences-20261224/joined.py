"""Long messages through the product as before and with each two sentences in a row looked up as one text, both in one process, a message at a time and in turn.
    python joined.py build <sets.json> <locomo-titled.json> <dates.json> <hop-sets.json> <reads-old.json> <shells-accept.json>
    python joined.py run <sets.json> <src dir> <bge-m3 dir> <instinct-2b dir> <adapter.safetensors> <out.jsonl> <set>
    python joined.py report <out.jsonl> ...        counts only
"As recorded" tries other rules on what the pairs read. Sets the rule was chosen on (ways.py): gpt, old. Sets it had not seen: LoCoMo's questions ("one"; "two" holds two of one conversation) and two writers' dated
ones, each inside a long message somebody else wrote around a hole; and "chat", those messages with nothing in the hole: whatever is given is wrong; and "alone", the same questions with nothing around them, tasks of several sentences
among them. A message the change cannot touch is recalled once. A set is a list of stores {store, facts, messages}."""
import json, os, random, re, statistics, sys, tempfile, threading, time
from contextlib import closing
from datetime import date
from pathlib import Path

BARS, WAYS = (.40, .45, .50, .55, .60, .70), ("now", "joined")
read = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
as_dict = lambda m: m if isinstance(m, dict) else dict(id=m[0], kind=m[1], text=m[2], right=m[3])


def build(out, locomo, dates, hop, old, shells):
    rng, shells, sets = random.Random(20261224), read(shells), dict(one=[], two=[], dated=[], gpt=[], old=[], chat=[], alone=[])
    every = {l: [(k, t) for k, v in kinds.items() for t in v] for l, kinds in shells.items()}

    def dress(m, more=None):
        kind, shell = rng.choice(every["zh" if re.search("[\u4e00-\u9fff]", m["text"]) else "en"]); text = shell.replace("{Q}", m["text"])
        return dict(m, kind=kind, text=text + (f" One more thing: {more['text']}" if more else ""), right=sorted({*m["right"], *(more["right"] if more else ())}))
    for store in read(locomo)["locomo-all"]:
        asked = [m for m in map(as_dict, store["messages"]) if m["right"]]; rng.shuffle(asked); new = lambda messages: dict(store=store["store"], facts=store["facts"], messages=messages)
        sets["one"].append(new([dress(m) for m in asked[:70]])); sets["two"].append(new([dict(dress(a, b), id=f"{a['id']}+{b['id']}") for a, b in zip(asked[70:100], asked[100:130])]))
    d = read(dates)
    for who in ("sonnet", "opus"): sets["dated"] += [dict(store=who, facts=s["facts"], messages=[dict(dress(m), id=f"{m['id']}/{n}") for m in map(as_dict, s["messages"]) for n in range(3)]) for s in d[who]]
    sets["gpt"] = [dict(s, messages=[m for m in map(as_dict, s["messages"]) if m["kind"] != "clean"]) for s in read(hop)["dev"]]
    o = read(old); facts = {}
    for k, text in o["facts"].items(): store, name = k.split("|"); facts.setdefault(store, {})[name] = text
    short = {str(s["store"]): s["facts"] for s in read(hop)["old"]}; assert {k: set(v) for k, v in short.items()} == {k: set(v) for k, v in facts.items()}
    sets["old"] = [dict(store=k, facts=v, messages=[dict(id=f"{r['id']}/{r['kind']}", kind=r["kind"], text=r["q"], right=r["yes"], unsure=r["unsure"]) for r in o["rows"] if str(r["store"]) == k and r["kind"] != "clean"]) for k, v in short.items()]
    plain = [dict(id=f"{l}{n}", kind=k, text=t.replace("{Q}", " ").strip(), right=[]) for l, some in every.items() for n, (k, t) in enumerate(some) if k != "request"]
    sets["chat"] = [dict(store=name, facts=s["facts"], messages=[dict(m, id=f"{name}/{m['id']}") for m in plain]) for name, s in (("dev", sets["gpt"][0]), ("sonnet", sets["dated"][0]), ("LoCoMo 3", sets["one"][2]), ("LoCoMo 7", sets["one"][6]), *((f"old {k}", sets["old"][k]) for k in (0, 5, 10, 15)))]
    h = read(hop); sets["alone"] = [dict(store=f"{name} {s['store']}", facts=s["facts"], messages=[m for m in map(as_dict, s["messages"]) if m.get("kind") in ("clean", None) or name == "ta1"]) for name, some in (("old", h["old"]), ("dev", h["dev"]), ("ta1", d["ta1"])) for s in some]
    Path(out).write_text(json.dumps(sets, ensure_ascii=False), encoding="utf-8", newline="\n"); print({k: (len(v), "stores", sum(len(s["messages"]) for s in v), "messages") for k, v in sets.items()})


def run(sets, src, bge, base, adapter, out, which):
    work = Path(tempfile.mkdtemp())
    os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                      SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
    sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
    import managed_server as server
    server.load_model(); server.load_judge(); assert server.STATE["judge"] and server.STATE["one_pass"]
    from agents_memory_ledger import config, core, sidecar, when
    from agents_memory_ledger.core import Memory
    from agents_memory_ledger.engine.semantic import judged_recall, pieces
    day, dated, added, both, told = [None], when.dated, pieces.added, pieces.lookups, []; core.when.dated = lambda text: dated(text, day[0]); KNOWN = dict(zip(("judge_profile", "judge_adapter_sha256"), next(iter(pieces.CUT))))

    def seen(provider, message, shown, fact, fits, identity, seconds, read=None, two=((), None)):
        """What each pair read, in the product's own terms, beside what the product makes of them."""
        told[:] = [list(shown), provider._sem_total_cap, [], []]
        for into, (texts, rows) in zip(told[2:], (read or ((), None), two)):
            for row in rows or ():
                f, text = fact(row["fact_id"]), texts[row["query"]]; words = bool(f and provider._retriever.relevant(text, [f], provider._min_coverage))
                into.append((row["fact_id"], round(row["strict"], 4), round(judged_recall.probability(row["strict"], words, row["rank"] == 0), 4), bool(f and fits(text, f, row["strict"]))))
        return added(provider, message, shown, fact, fits, identity, seconds, read, two)
    pieces.added = seen; start, asked = time.time(), 0; done = {json.loads(l)["id"] for l in Path(out).read_text(encoding="utf-8").splitlines()} if Path(out).exists() else set()
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http, open(out, "a", encoding="utf-8", newline="\n") as log:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        for store in read(sets)[which]:
            todo = [m for m in store["messages"] if m["id"] not in done]
            if not todo: continue
            with tempfile.TemporaryDirectory(prefix="pairs-") as tmp:
                root = Path(tmp); s = config.engine_settings(config.load(root, {})); s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=60000)
                with closing(Memory(root, s, mapped_facts=False)) as mem:
                    sys.modules[type(mem.provider).__mro__[1].__module__]._JUDGE_TIMEOUT = 60.0
                    server.DB = Path(mem.provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}
                    for name, (title, text, *keywords) in store["facts"].items():
                        a = mem.call("fact_store", dict(action="add", title=title, content=text, keywords=(keywords or [[]])[0], origin="said"))
                        if a.get("status") == "added": names[a["fact_id"]] = name
                    server.sync()
                    for n, m in enumerate(todo):
                        day[0] = date.fromisoformat(m["today"]) if m.get("today") else None; row = dict(id=m["id"], store=store["store"], kind=m.get("kind", ""), yes=m["right"], unsure=m.get("unsure", []), degraded="", given={}, ms={})
                        touched = bool(both(mem.provider, dated(m["text"], day[0]), KNOWN)[2])
                        for way in WAYS[::1 - 2 * (n % 2)] if touched else WAYS[1:]:
                            pieces.lookups = both if way == "joined" else lambda *a: (*both(*a)[:2], []); told.clear(); t = time.perf_counter(); got = mem.recall(m["text"], agent="bench", session_id=f"{way}/{m['id']}", source="person"); row["ms"][way] = round((time.perf_counter() - t) * 1000, 1)
                            row["given"][way] = [names[i] for i in got["fact_ids"]]; row["degraded"] = row["degraded"] or (got.get("degraded_reason") if got["degraded"] else "")
                            if way == "joined" and told: row.update(whole=[names[i] for i in told[0]], cap=told[1], read=[(names[i], *rest) for i, *rest in told[2]], two=[(names[i], *rest) for i, *rest in told[3]])
                        if not touched: row["given"]["now"], row["ms"]["now"] = row["given"]["joined"], row["ms"]["joined"]
                        asked += 1; log.write(json.dumps(dict(row, touched=touched)) + "\n")
                    log.flush()
            print(which, store["store"], len(names), "facts |", asked, "messages |", round(time.time() - start), "s", flush=True)
        http.shutdown()
    os._exit(0)


def interval(d, groups, n=2000):
    by = {}
    for x, g in zip(d, groups): by[g] = by.get(g, 0) + x
    v = list(by.values()); rng = random.Random(0); s = sorted(sum(rng.choices(v, k=len(v))) for _ in range(n)); return f"({s[n // 40]:+d} to {s[-n // 40 - 1]:+d})"


def more(r, bar=9, beside=0):
    """The facts the recorded pairs bring beside the whole message's: a sentence from .40, two in a row from *bar* (9: never), and where another fact was found
    from *beside*."""
    best = {}
    for pairs, alone, sure in ((r["read"], .40, 0), (r["two"], bar, beside)):
        needed = max(alone, sure) if r["whole"] or best else alone
        for name, _, p, fits in pairs:
            if name not in r["whole"] and fits and p >= needed: best[name] = max(best.get(name, 0), p)
    return sorted(best, key=lambda f: -best[f])[:max(0, r["cap"] - len(r["whole"]))]


def report(*paths):
    for p in paths:  # by store where there are few
        rows = [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines()]; late = sum(bool(r["degraded"]) for r in rows); rows = [r for r in rows if not r["degraded"]]
        for who in (None, *(names if 1 < len(names := dict.fromkeys(r["store"] for r in rows)) < 5 else ())):
            some = [r for r in rows if who in (None, r["store"])]
            if who and len(some) == len(rows): continue
            group = [r["id"].rsplit("/", 1)[0] if "/" in r["id"] and not r["id"][0].isdigit() else r["id"] for r in some]; group = [g.split("/")[0] if Path(p).stem.endswith("gpt") else g for g in group]
            tell = lambda given: [(len(set(g) & set(r["yes"])), len(set(g) - set(r["yes"]) - set(r["unsure"])), bool(set(g) & set(r["yes"]))) for g, r in zip(given, some)]; base = tell([r["given"]["now"] for r in some])
            def line(name, given, base=base): t = tell(given); d = [[int(a[i]) - int(b[i]) for a, b in zip(t, base)] for i in range(3)]; print(f"   {name}: right {sum(d[0]):+d} {interval(d[0], group)}, wrong {sum(d[1]):+d} {interval(d[1], group)}, messages with a right one {sum(d[2]):+d}")
            print(f"== {Path(p).stem} {who or ''}: {len(some)} messages in {len(set(group))} groups ({late} degraded left out), {sum(len(r['yes']) for r in some)} facts needed, {sum(r.get('touched', True) for r in some)} touched | now: right {sum(b[0] for b in base)}, wrong {sum(b[1] for b in base)}, messages with a right one {sum(b[2] for b in base)} | median {statistics.median([r['ms']['now'] for r in some if r.get('touched', True)] or [0]):.0f} -> {statistics.median([r['ms']['joined'] for r in some if r.get('touched', True)] or [0]):.0f} ms for those touched")
            line("two in a row too, the product", [r["given"]["joined"] for r in some])
            rule = lambda *how: [r["whole"] + more(r, *how) if r.get("two") else r["given"]["now"] for r in some]; none = tell(rule())  # without the second hop, on both sides
            for bar in BARS: line(f"  as recorded, those from {bar:.2f}", rule(bar), none)
            for beside in (.70, .80, .90, .95, 9): line(f"  as recorded, those from 0.50, beside another fact {f'from {beside:.2f}' if beside < 1 else 'never'}", rule(.50, beside), none)


if __name__ == "__main__": dict(build=build, run=run, report=report)[sys.argv[1]](*sys.argv[2:])
