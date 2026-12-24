"""Neighbouring sentences of a long message looked up together: every way of choosing what the judge reads, recorded once, then tried offline.
    python ways.py record <sets.json> <src dir> <bge-m3 dir> <instinct-2b dir> <adapter.safetensors> <out.jsonl> <set>
    python ways.py table <dir of the recordings: set.jsonl> <dir of joined.py's outputs>        counts only
A recorded message: texts [[first sentence, how many, characters]], read [[text, fact, reading, words in common, names fit]], picks {a way: [[text, fact,
closest?], ...]}, the closest first. The ways: "one": the closest pairs of a sentence and a fact. The others take each fact once, with its closest text: "two" (what
the product does): two sentences in a row, by the mean of their vectors; "two, own": by a vector of the two's own; "three": two or three in a row, by the mean;
"either": one or two, by their own vectors. What the whole message brings, and how much room is left beside it, comes from joined.py's outputs."""
import json, math, os, random, sys, tempfile, time
from contextlib import closing
from datetime import date
from itertools import groupby
from pathlib import Path


def record(sets, src, bge, base, adapter, out, which):
    work = Path(tempfile.mkdtemp())
    os.environ.update(SEMANTIC_MODEL=bge, SEMANTIC_DIM="1024", SEMANTIC_CACHE=str(work / "none"), SEMANTIC_DB=str(work / "unused.sqlite"), SEMANTIC_STORE_ID="offline", SEMANTIC_LOG="",
                      SEMANTIC_DEVICE="cuda", SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=base, SEMANTIC_JUDGE_ADAPTER=adapter, SEMANTIC_WIDE_HS="")
    sys.path[:0] = [src, str(Path(src, "agents_memory_ledger/engine/semantic"))]
    import numpy as np
    import managed_server as server
    server.load_model(); server.load_judge(); assert server.STATE["judge"] and server.STATE["one_pass"]
    from agents_memory_ledger import config, core, sidecar, when
    from agents_memory_ledger.core import Memory
    from agents_memory_ledger.engine.semantic import judged_recall, pieces
    day, dated = [None], when.dated; start, asked = time.time(), 0
    done = {json.loads(l)["id"] for l in Path(out).read_text(encoding="utf-8").splitlines()} if Path(out).exists() else set()


    def joined(parts):
        text = parts[0]
        for part in parts[1:]: text += (" " if text[-1].isascii() else "") + part
        return text


    with open(out, "a", encoding="utf-8", newline="\n") as log:
        for store in json.loads(Path(sets).read_text(encoding="utf-8"))[which]:
            todo = [m for m in store["messages"] if m["id"] not in done]
            if not todo: continue
            with tempfile.TemporaryDirectory(prefix="spans-") as tmp:
                root = Path(tmp); s = config.engine_settings(config.load(root, {}))
                with closing(Memory(root, s, mapped_facts=False)) as mem:
                    provider = mem.provider; server.DB = Path(provider.store.db_path).resolve(); server.STORE_ID, server.CACHE = sidecar.store_id(server.DB), root / "index"; server.CACHE.mkdir(); server.STATE.update(vecs={}, hashes={}); names = {}
                    for name, (title, text, *keywords) in store["facts"].items():
                        a = mem.call("fact_store", dict(action="add", title=title, content=text, keywords=(keywords or [[]])[0], origin="said"))
                        if a.get("status") == "added": names[a["fact_id"]] = name
                    server.sync(); facts = [f for f in server.read_facts() if server.current_vector(f) is not None]; held = np.stack([server.current_vector(f) for f in facts])
                    for n, m in enumerate(todo):
                        message = when.dated(m["text"], date.fromisoformat(m["today"])) if m.get("today") else m["text"]
                        cut = pieces.split(message); row = dict(id=m["id"], store=store["store"], kind=m["kind"], yes=m["right"], unsure=m.get("unsure", []), cut=len(cut), texts=[], read=[], picks={})
                        spans = [(i, k, text) for k in (1, 2, 3) for i in range(len(cut) - k + 1) if len(cut) > 1 and k < len(cut) and len(text := joined(cut[i:i + k])) <= judged_recall.MAX_QUERY_CHARS and provider._asks(text)]
                        if spans:
                            texts = [text for *_, text in spans]; size = np.array([k for _, k, _ in spans]); own, part = server._vectors(texts), server._vectors(cut); mean = own.copy()
                            for q, (i, k, _) in enumerate(spans): v = part[i:i + k].sum(0); mean[q] = v / np.linalg.norm(v)
                            near = {"own": own @ held.T, "mean": mean @ held.T}; picks = {}; s = near["own"][size == 1]
                            picks["one"] = [(q, int(i), i == s[q].argmax()) for _, q, i in sorted((-s[q, i], q, i) for q in range(len(s)) for i in np.argsort(-s[q], kind="stable")[:10])[:10]]
                            for way, (by, sizes) in {"two": ("mean", (2,)), "two, own": ("own", (2,)), "three": ("mean", (2, 3)), "either": ("own", (1, 2))}.items():
                                c = np.where(np.isin(size, sizes)[:, None], near[by], -9.0); best = c.max(0); picks[way] = [(int(c[:, i].argmax()), int(i), bool(best[i] >= c[c[:, i].argmax()].max())) for i in np.argsort(-best, kind="stable")[:10] if best[i] > -9]
                            pairs = sorted({(q, i) for some in picks.values() for q, i, _ in some}); read = [s for at in range(0, len(pairs), 48) for part in server._read_groups([(texts[q], [facts[i] for _, i in some]) for q, some in ((q, list(g)) for q, g in groupby(pairs[at:at + 48], key=lambda p: p[0]))]) for s in part]
                            row["texts"] = [[i, k, len(text)] for i, k, text in spans]; label = lambda i: names[facts[i]["fact_id"]]
                            row["read"] = [[q, label(i), round(float(s), 4), bool(provider._retriever.relevant(texts[q], [facts[i]], provider._min_coverage)), bool(provider._retriever.names_fit(texts[q], facts[i]))] for (q, i), s in zip(pairs, read, strict=True)]
                            row["picks"] = {way: [[q, label(i), bool(c)] for q, i, c in some] for way, some in picks.items()}
                        asked += 1; log.write(json.dumps(row) + "\n")
                    log.flush()
            print(which, store["store"], len(names), "facts |", asked, "messages |", round(time.time() - start), "s", flush=True)
    os._exit(0)


chance = lambda s, words, near: 1 / (1 + math.exp(-(.5502 * s + .5578 * words + 2.3547 * near - 2.1772)))  # judged_recall.probability
NOW, FREE, SURE = ("one", 5, .40, 0), 0, .90  # (way, how many, from which probability, and from which beside a fact already found)
WAYS = {"单句 10 对，后 5 对过 0.50": [NOW, ("one", 10, .50, FREE)], "每条事实只读一次，和最近的一句或两句（10 条，后 5 条过 0.50）": [("either", 5, .40, FREE), ("either", 10, .50, FREE)],
        "单句 5 对 + 两句 3 条，过 0.40": [NOW, ("two", 3, .40, FREE)], "单句 5 对 + 两句 3 条，过 0.50": [NOW, ("two", 3, .50, FREE)], "单句 5 对 + 两句 3 条，过 0.60": [NOW, ("two", 3, .60, FREE)],
        "3 条，过 0.50，已有别的事实时一条不给": [NOW, ("two", 3, .50, 9)], "3 条，过 0.50，已有别的事实时过 0.80": [NOW, ("two", 3, .50, .80)], "**3 条，过 0.50，已有别的事实时过 0.90**": [NOW, ("two", 3, .50, SURE)],
        "同上，5 条": [NOW, ("two", 5, .50, SURE)], "同上，8 条": [NOW, ("two", 8, .50, SURE)], "同上，3 条，两句的向量重新算": [NOW, ("two, own", 3, .50, SURE)], "同上，3 条，两句或三句": [NOW, ("three", 3, .50, SURE)]}


def bring(shown, cap, r, parts):
    """(the facts given, how many pairs were read): the sentences' part first, then what comes beside them."""
    told, best, pairs = {(q, f): (s, words, names) for q, f, s, words, names in r["read"]}, {}, set()
    for way, k, bar, beside in parts:
        needed, new = max(bar, beside) if shown or best else bar, {}
        for q, f, near in r["picks"].get(way, ())[:k]:
            pairs.add((q, f)); s, words, names = told[q, f]; p = chance(s, words, near)
            if f not in shown and p >= needed and (names or s >= 3.0): new[f] = max(new.get(f, 0), p)
        for f, p in new.items(): best[f] = max(best.get(f, 0), p)
    return set(shown + sorted(best, key=lambda f: -best[f])[:max(0, cap - len(shown))]), len(pairs)


def table(recorded, product):
    sys.path.insert(0, str(Path(__file__).resolve().parent)); from joined import interval  # joined.py beside this file
    load = lambda p: {r["id"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())}; sets = {}
    for p in sorted(Path(recorded).glob("*.jsonl")):
        a, b = load(p), load(Path(product, p.name))
        for i, r in a.items():
            if i in b and not b[i]["degraded"]: sets.setdefault(i.split("/")[0] + " long" if p.stem == "old" else p.stem, []).append((b[i].get("whole", b[i]["given"]["now"]), b[i].get("cap", 5), r, i.split("/")[0] if p.stem == "gpt" else i.rsplit("/", 1)[0] if p.stem in ("dated", "old") else i))
    def tally(rows, parts):
        out = []
        for shown, cap, r, _ in rows: got, n = bring(list(shown), cap, r, parts); out.append((len(got & set(r["yes"])), len(got - set(r["yes"]) - set(r["unsure"])), n))
        return out
    base = {k: tally(v, [NOW]) for k, v in sets.items()}; print("| |", " | ".join(f"{k}, {len(v)} messages" for k, v in sets.items()), "| pairs a message |"); print("| now |", " | ".join(f"right {sum(x[0] for x in t)}, wrong {sum(x[1] for x in t)}" for t in base.values()), f"| {sum(x[2] for t in base.values() for x in t) / sum(map(len, base.values())):.1f} |")
    for name, parts in WAYS.items():
        line, n = [], 0
        for k, rows in sets.items():
            t = tally(rows, parts); g = [r[3] for r in rows]; d = [[a[i] - b[i] for a, b in zip(t, base[k])] for i in (0, 1)]; n += sum(x[2] for x in t); line.append(f"对 {sum(d[0]):+d} {interval(d[0], g)}，错 {sum(d[1]):+d} {interval(d[1], g)}")
        print(f"| {name} |", " | ".join(line), f"| {n / sum(map(len, sets.values())):.1f} |")


if __name__ == "__main__": dict(record=record, table=table)[sys.argv[1]](*sys.argv[2:])
