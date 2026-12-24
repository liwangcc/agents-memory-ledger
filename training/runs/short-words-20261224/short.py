"""A search of one word (an English word, up to four Chinese characters): what the product shows, and what it would show were the word put to the judge otherwise.
    python short.py run <facts.json> <words.jsonl> <src dir> <bge-m3 dir> <instinct-2b dir> <adapter.safetensors> <out.jsonl>
    python short.py report <out.jsonl> ...         counts only
    EVERY=1 python short.py run ...                the word alone, read against every fact of the library: how deep to read, how far under the best
    python short.py depth <out.jsonl> ...
facts: {name: [title, text, [keywords]]}; a word: {id, q, kind, literal, right: [names], maybe: [names]}. A fact in maybe counts neither way."""
import json, os, sys, tempfile, threading, time
from contextlib import closing
from pathlib import Path

ZH = lambda q: any("一" <= c <= "鿿" for c in q)
WORDINGS = {"the word": lambda q: q, "a search for it": lambda q: f"关于「{q}」的记录" if ZH(q) else f"Notes about {q}",
            "a question about it": lambda q: f"「{q}」是怎么定的，有什么要注意的？" if ZH(q) else f"What was decided about {q}, and what should I watch for?"}


def run(facts, words, src, bge, base, adapter, out):
    work = Path(tempfile.mkdtemp())
    os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                      SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
    sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
    import numpy as np
    import managed_server as server
    server.load_model(); server.load_judge(); server.wide_judge.load(server.STATE, None, "instinct-2b-int8", True, lambda *a: print("wide judge:", *a)); assert server.STATE["wide_profile"] and server.STATE["one_pass"]
    from agents_memory_ledger import config, sidecar
    from agents_memory_ledger.core import Memory
    from agents_memory_ledger.engine.semantic import wide_recall
    facts, words, start = json.loads(Path(facts).read_text(encoding="utf-8")), [json.loads(l) for l in Path(words).read_text(encoding="utf-8").splitlines() if l.strip()], time.time(); wide_recall.TIMEOUT = 60.0
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http, tempfile.TemporaryDirectory(prefix="short-") as tmp, open(out, "w", encoding="utf-8", newline="\n") as log:
        threading.Thread(target=http.serve_forever, daemon=True).start(); root = Path(tmp); s = config.engine_settings(config.load(root, {}))
        s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_wide=True, semantic_expand=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=60000)
        with closing(Memory(root, s, mapped_facts=False)) as mem:
            server.DB = Path(mem.provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names, doc = {}, {}
            for name, (title, text, keywords) in facts.items():
                a = mem.call("fact_store", dict(action="add", title=title, content=text, keywords=keywords, origin="said"))
                if a.get("status") == "added": names[a["fact_id"]] = name
            server.sync(); ids = list(names); held = np.stack([server.STATE["vecs"][i] for i in ids]); doc = {f["fact_id"]: server.judge_doc(f["content"], f["tags"]) for f in server.read_facts()}; print(len(names), "facts of", len(facts))
            read, ask = [], mem.provider._wide_scores
            mem.provider._wide_scores = lambda *a, **k: (rows := ask(*a, **k), read.extend(rows))[0]
            for w in words:
                read.clear(); got = mem.recall(w["q"], agent="bench", session_id=w["id"], source="explicit"); shown = [names[i] for i in got["fact_ids"]]
                wanted = [i for i in ids if names[i] in w["right"] or names[i] in w["maybe"]]; rows = {}
                for how, put in (list(WORDINGS.items())[:1] if os.environ.get("EVERY") else WORDINGS.items()):
                    cos = held @ np.asarray(server.STATE["model"].encode([put(w["q"])], normalize_embeddings=True, show_progress_bar=False)[0], dtype=np.float32); order = list(np.argsort(-cos)); lexical = [f["fact_id"] for f in mem.provider._retriever.search(put(w["q"]), min_trust=.3, limit=10)]
                    pool = list(dict.fromkeys([*lexical, *(ids[n] for n in order[:10])])); both = list(dict.fromkeys([*pool, *(ids if os.environ.get("EVERY") else wanted)]))
                    try: server.wide_judge.switch(server.STATE["judge"][1], False); strict = server.judge_scores(put(w["q"]), [doc[i] for i in both])["strict"]
                    finally: server.wide_judge.switch(server.STATE["judge"][1], True)
                    rows[how] = {names[i]: [round(v, 4), order.index(ids.index(i)), i in lexical, i in pool] for i, v in zip(both, strict)}
                log.write(json.dumps(dict(w, shown=shown, pointed=len(read), degraded=got.get("degraded_reason") if got["degraded"] else "", stages=got["stages"], rows=rows), ensure_ascii=False) + "\n")
        http.shutdown()
    print(len(words), "words", round(time.time() - start), "s", flush=True); os._exit(0)


def lay(rows, gap=3.0, floor=-2.5, most=5):
    order = sorted((n for n, r in rows.items() if r[3]), key=lambda n: -rows[n][0]); return [n for n in order[:most] if rows[n][0] >= floor and rows[n][0] >= rows[order[0]][0] - gap]


def report(*paths):
    words = [json.loads(l) for p in paths for l in Path(p).read_text(encoding="utf-8").splitlines()]; print(len(words), "words,", sum(bool(w["degraded"]) for w in words), "degraded; the judge was asked for", sum(w["pointed"] > 0 for w in words))
    groups = {"all": words, **{k: [w for w in words if w["kind"] == k] for k in ("zh2", "zh4", "en", "name")}, "in the fact as typed": [w for w in words if w["literal"]], "not in the fact": [w for w in words if not w["literal"] and w["right"]]}
    rules = {"the product": lambda w: w["shown"], **{f"{how}": (lambda w, how=how: lay(w["rows"][how])) for how in WORDINGS}, **{f"the word, floor {f}": (lambda w, f=f: lay(w["rows"]["the word"], floor=f)) for f in (-4, -6, -99)}, **{f"{how}, floor -4": (lambda w, how=how: lay(w["rows"][how], floor=-4)) for how in list(WORDINGS)[1:]}}
    for g, some in groups.items():
        asked, none = [w for w in some if w["right"]], [w for w in some if not w["right"]]; print(f"== {g}: {len(asked)} words with an answer ({sum(len(w['right']) for w in asked)} facts), {len(none)} without")
        for how in WORDINGS if g == "all" else ["the word"]: print(f"   in the pool, put as {how}: {sum(any(w['rows'][how][n][3] for n in w['right'] if n in w['rows'][how]) for w in asked)} words have one of theirs, {sum(w['rows'][how][n][3] for w in asked for n in w['right'] if n in w['rows'][how])} facts")
        for title, rule in rules.items():
            got = [(set(rule(w)), set(w["right"]), set(w["maybe"])) for w in asked]; print(f"   {title:32s} one of them shown {sum(bool(s & r) for s, r, _ in got)}, all {sum(r <= s for s, r, _ in got)}; right {sum(len(s & r) for s, r, _ in got)}, wrong {sum(len(s - r - m) for s, r, m in got)}, nothing {sum(not s for s, _, _ in got)} | without an answer: {sum(len(set(rule(w)) - set(w['maybe'])) for w in none)} facts, nothing for {sum(not rule(w) for w in none)}")


def depth(*paths):
    sets = {Path(p).stem: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines()] for p in paths}
    for deep, gap, floor in [(d, g, f) for d in (10, 15, 20, 30, 40, 999) for g, f in ((3.0, -2.5), (2.0, -2.5), (1.5, -2.5), (3.0, -1.5), (2.0, -1.5), (1.5, -1.5))]:
        out = []
        for name, words in sets.items():
            asked, none = [w for w in words if w["right"]], [w for w in words if not w["right"]]; rule = lambda w: lay({n: [s, r, lex, lex or r < deep] for n, (s, r, lex, _) in w["rows"]["the word"].items()}, gap, floor)
            got = [(set(rule(w)), set(w["right"]), set(w["maybe"])) for w in asked]; out.append(f"{name}: hit {sum(bool(s & r) for s, r, _ in got)} all {sum(r <= s for s, r, _ in got)} right {sum(len(s & r) for s, r, _ in got)} wrong {sum(len(s - r - m) for s, r, m in got)} +{sum(len(set(rule(w)) - set(w['maybe'])) for w in none)}")
        print(f"{deep:4d} closest, within {gap}, floor {floor}:  ", "   ".join(out))


if __name__ == "__main__": dict(run=run, report=report, depth=depth)[sys.argv[1]](*sys.argv[2:])
