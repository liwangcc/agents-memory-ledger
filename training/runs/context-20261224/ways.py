"""The push path of the product on whole sets, each message read in several ways, recorded once so that rules can be tried offline.
    python ways.py <sets.json> <src dir> <bge-m3 dir> <instinct-2b dir> <adapter.safetensors> <out.jsonl> <set> <way> [way ...]
A set is a list of stores {store, facts: {name: [title, text, [keywords]]}, messages: [{id, kind, text, before, right, today}]}; before: the
agent's words the message answers, or "". A way is a wording of the query: m (the message alone, as the product reads it) or <form>:<cut>,
FORMS and CUTS below; typed: the message without its days worked out.
Retrieval, the base's checks, the cut into sentences and the judge are the product's (INT8). For each way: the cosine and rank of the facts any
way brings among its DEPTH closest, the adapter's reading and the bare base's. No decision is made here. Goes on where it stopped."""
import json, os, sys, tempfile, threading, time
from contextlib import closing
from datetime import date
from pathlib import Path
from unittest.mock import patch

sets, src, bge, base, adapter, out, which, *ways = sys.argv[1:]
DEPTH, PIECES = int(os.environ.get("DEPTH", "8")), int(os.environ.get("PIECES", "10"))
work = Path(tempfile.mkdtemp())
os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                  SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
import numpy as np
import managed_server as server
import wide_judge
server.load_model(); server.load_judge(); assert server.STATE["judge"] and server.STATE["one_pass"], "the judge or the one-pass reader is missing"
from agents_memory_ledger import config, core, sidecar, user_input, when
from agents_memory_ledger.core import Memory
from agents_memory_ledger.engine.semantic import judged_recall, pieces

LIMIT, HEAD, TAIL, STRICT = judged_recall.MAX_QUERY_CHARS, server._JUDGE_HEAD, server._JUDGE_TAIL, server._JUDGE_READINGS["strict"]
zh = lambda t: any("\u4e00" <= c <= "\u9fff" for c in t)
CUTS = {"t120": lambda t: t[-120:].lstrip(), "t200": lambda t: t[-200:].lstrip(), "t400": lambda t: t[-400:].lstrip(), "e240": lambda t: user_input.ends(t, 240), "e400": lambda t: user_input.ends(t, 400), "e800": lambda t: user_input.ends(t, 800)}
FORMS = {  # *c*: what is kept of the agent's words, *m*: the message
    "plain": lambda c, m: f"{c}\n{m}",
    "told": lambda c, m: (f"（助手刚说：{c}）\n{m}" if zh(m + c) else f"(The assistant had just said: {c})\n{m}"),
    "roles": lambda c, m: f"Assistant: {c}\nUser: {m}",
    "after": lambda c, m: (f"{m}\n（这是在回助手的话：{c}）" if zh(m + c) else f"{m}\n(in reply to the assistant: {c})"),
    "alone": lambda c, m: c}


def worded(way, m, before, raw):
    if way == "m": return m
    if way == "typed": return raw
    form, _, cut = way.partition(":"); return FORMS[form](" ".join(CUTS[cut](before).split()), m) if before else m


def read(texts):
    """the shipped adapter's logits, then the bare base's (BARE=0: not read, the first again)"""
    model = server.STATE["judge"][1]; a = server._judge_whole(texts)
    if os.environ.get("BARE") == "0": return a, a
    wide_judge.switch(model, False)
    try: return a, server._judge_whole(texts)
    finally: wide_judge.switch(model, True)


done = {json.loads(l)["id"] for l in Path(out).read_text(encoding="utf-8").splitlines()} if Path(out).exists() else set(); start, asked, day = time.time(), 0, [None]; dated = when.dated
core.when.dated = lambda text: dated(text, day[0])
with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http, open(out, "a", encoding="utf-8", newline="\n") as log:
    threading.Thread(target=http.serve_forever, daemon=True).start()
    for store in json.loads(Path(sets).read_text(encoding="utf-8"))[which]:
        todo = [m for m in store["messages"] if m["id"] not in done]
        if not todo: continue
        with tempfile.TemporaryDirectory(prefix="ways-") as tmp:
            root = Path(tmp); s = config.engine_settings(config.load(root, {}))
            s.update(semantic_enabled=True, semantic_url=f"http://127.0.0.1:{http.server_port}", semantic_judge=True, semantic_judge_model=server.JUDGE, semantic_timeout_ms=60000, semantic_two_hop=False)
            with closing(Memory(root, s, mapped_facts=False)) as mem:
                server.DB = Path(mem.provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}
                for name, (title, text, *keywords) in store["facts"].items():
                    a = mem.call("fact_store", dict(action="add", title=title, content=text, keywords=(keywords or [[]])[0], origin="said"))
                    if a.get("status") == "added": names[a["fact_id"]] = name
                server.sync(); ids = list(names); held = np.stack([server.STATE["vecs"][i] for i in ids]); docs = {f["fact_id"]: server.judge_doc(f["content"], f["tags"]) for f in server.read_facts()}; seen = {}
                encode = lambda texts: np.asarray(server.STATE["model"].encode(texts, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32) @ held.T

                def on_push(rows, base_, words, ask, tau, cap, addable, *a, **k):
                    seen.update(ask=ask, cap=cap, base=[names[i] for i in base_], words=sorted(names[i] for i in words), product={names[f["fact_id"]]: round(f["strict"], 4) for f in rows if "strict" in f})
                    return [], []

                def fact(i, known={}):
                    if (store["store"], i) not in known: known[store["store"], i] = dict(mem.provider._store.read("SELECT fact_id, content, tags, trust_score FROM facts WHERE fact_id = ?", (i,))[0])
                    return known[store["store"], i]

                def fits(text, f): return bool(mem.provider._recallable(f) and mem.provider._retriever.names_fit(text, f))

                def matrix(m):
                    """also for a message the product looks nothing up for: too short on its own"""
                    provider, texts = mem.provider, {}; seen.setdefault("base", []); seen.setdefault("words", []); seen.setdefault("ask", False)
                    raw = user_input.ends(m["text"], 32 * LIMIT); message = core.when.dated(raw); raw, query = user_input.ends(raw, LIMIT), user_input.ends(message, LIMIT)
                    for w in ways: texts[w] = worded(w, query, m.get("before") or "", raw)
                    with server.LOCK:
                        cos = encode(list(texts.values())); order = np.argsort(-cos, axis=1, kind="stable"); rank = np.empty_like(order); np.put_along_axis(rank, order, np.arange(len(ids))[None].repeat(len(cos), 0), 1)
                        pool = sorted({int(i) for o in order for i in o[:DEPTH]} | {ids.index(i) for i in names if names[i] in seen["base"]}); seen["facts"] = [names[ids[i]] for i in pool]; seen["ways"] = {}
                        for n, (w, q) in enumerate(texts.items()):
                            a, b = read([server.pair_prefix(HEAD, STRICT, q) + docs[ids[i]] + TAIL for i in pool])
                            seen["ways"][w] = dict(same=q == query and w != "m", adapter=[round(v, 4) for v in a], base=[round(v, 4) for v in b], cos=[round(float(cos[n, i]), 4) for i in pool], rank=[int(rank[n, i]) for i in pool],
                                                   words=[int(bool(provider._retriever.relevant(q, [fact(ids[i])], provider._min_coverage))) for i in pool], fits=[int(fits(q, fact(ids[i]))) for i in pool])
                        cut = pieces.split(message); ask = [p for p in cut if provider._asks(p)] if len(cut) > 1 else []; seen["pieces"] = []; seen["cut"] = len(cut)
                        if ask:
                            c = encode(ask); near = np.argsort(-c, axis=1, kind="stable")[:, :PIECES]; best = sorted(((float(c[q, i]), q, r, int(i)) for q in range(len(ask)) for r, i in enumerate(near[q])), key=lambda x: (-x[0], x[1], x[2]))[:PIECES]
                            a, b = read([server.pair_prefix(HEAD, STRICT, ask[q]) + docs[ids[i]] + TAIL for _, q, _, i in best])
                            seen["pieces"] = [dict(q=q, f=names[ids[i]], rank=r, s=round(x, 4), base=round(y, 4), words=int(bool(provider._retriever.relevant(ask[q], [fact(ids[i])], provider._min_coverage))), ok=int(fits(ask[q], fact(ids[i])))) for (_, q, r, i), x, y in zip(best, a, b)]
                with patch.object(judged_recall, "decide", on_push), patch.object(pieces, "added", lambda *a: []):
                    for m in todo:
                        seen.clear(); day[0] = date.fromisoformat(m["today"]) if m.get("today") else None; got = mem.recall(m["text"], agent="bench", session_id=m["id"], source="person"); matrix(m)
                        log.write(json.dumps(dict(id=m["id"], store=store["store"], kind=m.get("kind", ""), degraded=got.get("degraded_reason") if got["degraded"] else "", **seen), ensure_ascii=False) + "\n"); asked += 1
                        if asked % 40 == 0: log.flush(); print(which, store["store"], asked, "messages", round(time.time() - start), "s", flush=True)
                log.flush()
        print(which, store["store"], len(names), "facts of", len(store["facts"]), "|", asked, "messages", round(time.time() - start), "s", flush=True)
    http.shutdown()
print("finished", flush=True); os._exit(0)
