"""A fact that a rare word of its title or keywords points to from one sentence of a long message, read with that sentence and with four passages around it (PICK.md). CUDA.
    python passages.py <src dir of the product> <bge-m3 dir> <instinct-2b dir> <adapter.safetensors> <plan.json of pick_hard.py> <out.jsonl>        PYTHONPATH: the folder of replay.py, and the English stemmer
One line a message of three sentences and more: {set, id, store, n, main, found: [{fact, df, word, at, cos, reads: {text's name: [characters, asked, words, fits, logit, main read this very pair]}}]}
The stores are written by the product, the sentences are the product's, of the text as it had it on the day of the record (when.dated). First CHECK pairs of the record are read again; a difference of 1 stops it.
NAMES=<tokenizer.json of the judge>: by names in place of rare words (names.py, PICK-names.md), in every message, and only the sentence and on300. Then "found" holds two choices of four facts (most: the first two, three or all are tried): "rare", the name that fewest
facts carry first, then the closer sentence; "near", the closer sentence first, whatever its name."""
import hashlib, json, os, random, re, sys, tempfile, time
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

SHIPPED = "3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2"; RARE_DF, MOST, CHECK, NAME_DF = 3, 2, 200, 20  # a name that more facts than NAME_DF carry points to none of them (who speaks in a chat)
TEXTS = {"on150": (0, 150), "on300": (0, 300), "back150": (1, 150), "back300": (1, 300)}  # how many sentences before the one with the word, characters at the most
LATIN, CJK = re.compile(r"[a-z0-9][a-z0-9_.+#/-]*[a-z0-9+#]|[a-z0-9]"), re.compile(r"[\u3400-\u9fff]+")


def bits(text):
    """routes.bits of branch coarse-routes: words of a Latin script and numbers, pairs of Chinese characters."""
    low = (text or "").casefold(); return {w for w in LATIN.findall(low) if len(w) > 1} | {run[i:i + 2] for run in CJK.findall(low) for i in range(len(run) - 1)}


def joined(parts):
    out = parts[0]
    for p in parts[1:]: out += (" " if out[-1].isascii() else "") + p  # as pieces.lookups joins two in a row
    return out


def passage(cut, at, before, most):
    start = at - before if at >= before and len(joined(cut[at - before:at + 1])) <= most else at; end = at + 1
    while end < len(cut) and len(joined(cut[start:end + 1])) <= most: end += 1
    return joined(cut[start:end])


def by_names(tokenizer):
    """[({name}, {phrase})] of facts by the judge's own vocabulary, and names.stands."""
    from tokenizers import Tokenizer
    import names
    tok = Tokenizer.from_file(tokenizer); n = names.Names(lambda s: tok.encode(s, add_special_tokens=False).offsets); return n.of_fact, names.stands


def main(src, bge, base, adapter, plan, out):
    named = by_names(os.environ["NAMES"]) if os.environ.get("NAMES") else None; shapes = {k: v for k, v in TEXTS.items() if not named or k == "on300"}
    work = Path(tempfile.mkdtemp())
    os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                      SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
    sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
    import managed_server as server
    from replay import given, load, messages
    assert hashlib.sha256(Path(adapter).read_bytes()).hexdigest() == SHIPPED; server.load_model(); server.load_judge(); assert server.STATE["judge"] and server.STATE["one_pass"]
    from agents_memory_ledger import config, sidecar, user_input, when
    from agents_memory_ledger.core import Memory
    from agents_memory_ledger.engine.holographic import retrieval
    from agents_memory_ledger.engine.semantic import pieces
    for c in vars(retrieval).values():  # the advice after a fact is added: it changes nothing in the store and takes most of the time
        if isinstance(c, type) and "write_check" in vars(c): c.write_check = lambda *a, **k: {"similar": [], "possible_conflicts": []}
    plan = json.loads(Path(plan).read_text(encoding="utf-8")); every, days, n, start = {}, [date(2026, 12, 28) - timedelta(k) for k in range(10)], Counter(), time.time()
    for key, s in plan["sets"].items():
        rec = {k: v for r in s["records"] for k, v in load(str(Path(plan["root"]) / "e0" / f"{r}.jsonl")).items()}; facts = {st["store"]: st["facts"] for st in json.loads(Path(s["path"]).read_text(encoding="utf-8"))[s["name"]]}
        for m in messages(s["path"], s["name"]):
            r = rec.get(m["id"])
            if r is None or r["degraded"] or not r["reads"]: continue
            def seen(day):  # how many of the record's texts this day's wording does not have
                t = when.dated(user_input.ends(m["text"], 16000), day); cut = set(pieces.split(t)); return sum(x[1] != user_input.ends(t, 500) if x[0] == "whole" else x[1] not in cut for x in r["reads"] if x[0] in ("whole", "piece")), t
            miss, text = min((seen(d) for d in ([date.fromisoformat(m["today"])] if m.get("today") else days)), key=lambda x: x[0]); cut = pieces.split(text)
            cut = cut or [text]
            if len(cut) < 3 and not named: continue
            n["messages"] += 1; n["whose texts are not all the record's"] += miss > 0; every.setdefault((key, m["store"]), (facts[m["store"]], []))[1].append((m, r, cut))
    print(dict(n), len(every), "stores", round(time.time() - start), "s", flush=True)

    def opened(facts, tmp, use):
        root = Path(tmp); s = config.engine_settings(config.load(root, {})); s.update(semantic_enabled=False)
        with closing(Memory(root, s, mapped_facts=False)) as mem:
            p, names = mem.provider, {}
            for name, (title, text, keywords) in facts.items():
                a = mem.call("fact_store", dict(action="add", title=title, content=text, keywords=keywords, origin="said"))
                if a.get("status") == "added": names[a["fact_id"]] = name
            server.DB = Path(p.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); server.sync()
            return use(p, {names[f["fact_id"]]: f for f in server.read_facts() if f["fact_id"] in names})

    def read(asks):
        """{(text, fact's name): logit} of [(text, name, row)], a text's facts in one group, about 48 pairs a call."""
        by, got, some = defaultdict(dict), {}, []
        for t, f, row in asks: by[t][f] = row
        def go():
            with server.LOCK: scores = server._read_groups([(t, list(fs.values())) for t, fs in some])
            for (t, fs), v in zip(some, scores): got.update({(t, f): x for f, x in zip(fs, v)})
            some.clear()
        for x in by.items():
            some.append(x)
            if sum(len(fs) for _, fs in some) >= 48: go()
        if some: go()
        return got

    rng = random.Random(20261228); differ = []
    for key in rng.sample(sorted(every, key=str), min(10, len(every))):
        facts, ms = every[key]; pairs = [x for _, r, _ in ms for x in r["reads"] if x[0] in ("whole", "piece") and x[6] is not None]; pairs = rng.sample(pairs, min(CHECK // 10, len(pairs)))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp: got = opened(facts, tmp, lambda p, row: read([(x[1], x[2], row[x[2]]) for x in pairs if x[2] in row]))
        differ += [abs(got[x[1], x[2]] - x[6]) for x in pairs if (x[1], x[2]) in got]
    print(f"read again: {len(differ)} pairs of the record, largest difference {max(differ):.3f}, mean {sum(differ) / len(differ):.3f}, {time.time() - start:.0f} s", flush=True)
    if max(differ) >= 1: print("another text was fed: stopped", flush=True); os._exit(1)
    total = 0
    with open(out, "w", encoding="utf-8", newline="\n") as log:
        for (key, store), (facts, ms) in every.items():
            def use(p, row):
                words = {f: bits(" ".join(k for k in (facts[f][0], *facts[f][2]) if k)) for f in row}; df = Counter(b for v in words.values() for b in v); rare = defaultdict(list); lines, asks = [], []
                for f, v in words.items():
                    for b in v:
                        if df[b] <= RARE_DF: rare[b].append(f)
                if named:
                    said = {f: named[0](facts[f][0], facts[f][2]) for f in row}; every_name = {w for some, _ in said.values() for w in some}
                    for f, (some, _) in said.items(): low = " , ".join(" ".join(k.casefold().split()) for k in (facts[f][0], *facts[f][2]) if k); some |= {w for w in every_name if w in low and named[1](w, low)}  # a name in one fact is one in all
                    df = Counter(w for v in said.values() for part in v for w in part); rare = defaultdict(list)
                    for f, (some, phrases) in said.items():
                        for w in {x for x in some if df[x] <= NAME_DF} | {x for x in phrases if df[x] <= RARE_DF}: rare[w].append(f)
                with server.LOCK: vectors = server._vectors([t for _, _, cut in ms for t in cut]); held, cos = server._held_and_cosines(vectors, list(row.values()), 0.3)
                at_fact = {f["fact_id"]: j for j, (f, _) in enumerate(held)}; first = 0
                for m, r, cut in ms:
                    given_by_main = set(given(r, acts=True)) | set(r["given"]); hits = defaultdict(list)
                    for i, t in enumerate(cut):
                        low = " ".join(t.casefold().split())
                        for b in ([w for w in rare if w in low and named[1](w, low)] if named else bits(t) & rare.keys()):
                            for f in rare[b]:
                                j = at_fact.get(row[f]["fact_id"])
                                if f not in given_by_main and j is not None: hits[f].append((df[b], -float(cos[first + i, j]), i, b))
                    first += len(cut); found = {}; mains = {(x[1], x[2]) for x in r["reads"] if x[0] in ("whole", "piece", "two")}
                    for order, by in dict(rare=lambda x: x[:3], near=lambda x: (x[1], x[0], x[2])).items():
                        some = found[order] = []
                        for f, (d, c, i, b) in sorted(((f, min(v, key=by)) for f, v in hits.items()), key=lambda x: (by(x[1]), x[0])):
                            if len(some) == (4 if named else MOST) or order == "near" and not named: break
                            if not p._recallable(row[f]): continue
                            texts = {"sentence": cut[i], **{k: passage(cut, i, *v) for k, v in shapes.items()}}
                            reads = {k: [len(t), int(bool(p._asks(t))), int(bool(p._retriever.relevant(t, [row[f]], p._min_coverage))), int(bool(p._retriever.names_fit(t, row[f]))), t, int((t, f) in mains)] for k, t in texts.items()}
                            asks += [(t, f, row[f]) for t in set(texts.values())]; some.append(dict(fact=f, df=d, word=b, at=i, cos=round(-c, 4), reads=reads))
                    lines.append(dict(set=key, id=m["id"], store=store, n=len(cut), main=sorted(given_by_main), rare=len(hits), found=found if named else found["rare"]))
                got = read(asks); count[0] += len(got)
                for l in lines:
                    for x in (x for some in (l["found"].values() if named else [l["found"]]) for x in some):
                        for v in x["reads"].values(): v[4] = round(got[v[4], x["fact"]], 4)
                    log.write(json.dumps(l, ensure_ascii=False) + "\n")
                log.flush()
            count = [total]
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp: opened(facts, tmp, use)
            total = count[0]; print(key, store, len(ms), "messages |", total, "pairs read |", round(time.time() - start), "s", flush=True)
    assert server.STATE["one_pass"], "the one-pass reader gave up"; print("done", total, "pairs", round(time.time() - start), "s", flush=True); os._exit(0)


if __name__ == "__main__": main(*sys.argv[1:])
