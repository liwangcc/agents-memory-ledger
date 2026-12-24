"""What the reader says of a bank's facts for each thing an agent did first (acts.py), beside what it says for the message itself.

    python read_acts.py <sets.json of play.py> <src dir> <bge-m3 dir> <instinct-2b dir> <adapter.safetensors> <out.jsonl> <set> <acts.jsonl>

One line a message: {id, store, order: [the 40 facts closest to the message], own: [[fact, rank, words, logit] of its 10 closest],
acts: [{tool, order: [the 20 facts closest to the act], after: [[fact, rank by the act, rank by the message and the act as one text, words, logit]]}]}.
An act is read behind the message, against the 5 facts closest to it by either. READ_REPLY=1: and the message behind the agent's reply before it. READ_SAY=1: the act as a request in the message's
language ("Run this for me: ..."), behind the message; READ_SAY=2: that request alone."""
import json, os, re, sys, tempfile, time
from contextlib import closing
from pathlib import Path

ROOM = 1200  # characters of an act
SAY = {"run": ("帮我跑这条命令：", "Run this for me: "), "write_file": ("帮我写这个文件：", "Write this file for me: "), "edit_file": ("帮我改这个文件：", "Change this file for me: "),
       "read_file": ("帮我看这个文件：", "Read this file for me: "), "search": ("帮我在项目里搜：", "Search the project for this: "), "web_search": ("帮我上网查：", "Look this up for me: "),
       "send": ("帮我发出去：", "Send this for me: ")}


def said_as(message, call): return (SAY[call["tool"]][not re.search("[\u4e00-\u9fff]", message)] + call["input"])[:ROOM]


def calls(row): text = row["text"]; return json.loads(text[text.index("{"):text.rindex("}") + 1])["calls"]


def run(sets, src, bge, base, adapter, out, which, acts):
    work = Path(tempfile.mkdtemp())
    os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                      SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
    sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
    import managed_server as server
    server.load_model(); server.load_judge(); assert server.STATE["judge"] and server.STATE["one_pass"]
    from agents_memory_ledger import config, sidecar
    from agents_memory_ledger.core import Memory
    did = {r["id"]: calls(r) for r in map(json.loads, Path(acts).read_text(encoding="utf-8").splitlines())}
    done = {json.loads(l)["id"] for l in Path(out).read_text(encoding="utf-8").splitlines()} if Path(out).exists() else set(); start, pairs = time.time(), 0
    with open(out, "a", encoding="utf-8", newline="\n") as log:
        for store in json.loads(Path(sets).read_text(encoding="utf-8"))[which]:
            todo = [m for m in store["messages"] if m["id"] in did and m["id"] not in done]
            if not todo: continue
            with tempfile.TemporaryDirectory(prefix="acts-") as tmp:
                root = Path(tmp); s = config.engine_settings(config.load(root, {})); s.update(semantic_enabled=False)
                with closing(Memory(root, s, mapped_facts=False)) as mem:
                    provider = mem.provider; server.DB = Path(provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}
                    for name, (title, text, keywords) in store["facts"].items():
                        a = mem.call("fact_store", dict(action="add", title=title, content=text, keywords=keywords, origin="said"))
                        if a.get("status") == "added": names[a["fact_id"]] = name
                    server.sync(); held = {r["fact_id"]: dict(r) for r in provider.store.read("SELECT fact_id, content, tags, trust_score FROM facts")}; facts = server.read_facts(); by = {f["fact_id"]: f for f in facts}
                    words = lambda text, i: int(bool(provider._retriever.relevant(text, [held[i]], provider._min_coverage)))
                    ranked = lambda vector: (lambda cos: sorted(cos, key=cos.get, reverse=True))(server._cosines(vector, facts, 0.0))
                    for m in todo:
                        done_ = [f"{c['tool']}: {c['input']}"[:ROOM] for c in did[m["id"]]]
                        with server.LOCK:
                            said = m["text"] if len(m["text"]) <= 500 else m["text"][:250] + "\n" + m["text"][-250:]; vectors = server._vectors([said, *done_, *(f"{said}\n{act}" for act in done_)]); own = ranked(vectors[0]); reply = " ".join((m.get("before") or "").split()); reply = reply if len(reply) <= 400 else reply[:200] + " " + reply[-200:]; behind = f"{reply}\n{said}" if reply and os.environ.get("READ_REPLY") else said; reads, asked = [], [("own", said, i, n, n) for n, i in enumerate(own[:10])]; orders = []
                            for k, act in enumerate(done_):
                                order, both = ranked(vectors[k + 1]), ranked(vectors[k + 1 + len(done_)]); orders.append(order)
                                for i in dict.fromkeys(order[:5] + both[:5]): asked.append((f"after{k}", {"": f"{behind}\n{act}", "1": f"{behind}\n{said_as(said, did[m['id']][k])}", "2": said_as(said, did[m["id"]][k])}[os.environ.get("READ_SAY", "")], i, order.index(i), both.index(i)))
                            for at in range(0, len(asked), 16): reads += server._judge_whole([server._pair(q, by[i]) for _, q, i, *_ in asked[at:at + 16]])
                        pairs += len(asked); rows = {}
                        for (way, q, i, n, b), s in zip(asked, reads): rows.setdefault(way, []).append([names[i], n, words(q, i), round(s, 3)] if way == "own" else [names[i], n, b, words(q, i), round(s, 3)])
                        log.write(json.dumps(dict(id=m["id"], store=store["store"], order=[names[i] for i in own[:40]], own=rows["own"],
                                                  acts=[dict(tool=c["tool"], order=[names[i] for i in orders[k][:20]], after=rows[f"after{k}"]) for k, c in enumerate(did[m["id"]])])) + "\n")
                    log.flush()
            print(which, store["store"], len(names), "facts |", pairs, "pairs |", round(time.time() - start), "s", flush=True)
    os._exit(0)


if __name__ == "__main__": run(*sys.argv[1:])
