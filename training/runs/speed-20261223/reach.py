"""Which second source brings the evidence the pool lacks, for the same number of facts more: BGE-M3's own three heads, the closest facts of
the best ones read, and the word search of widen.py. Counts questions and evidence reached; nothing is judged here.
    python reach.py <sets.json> <bge-m3 dir> <src dir with widen.py> <out.json>"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from transformers import AutoModel, AutoTokenizer

sets, bge, src, out = sys.argv[1:]; sys.path.insert(0, src)
from agents_memory_ledger.engine.semantic import widen
tok, model = AutoTokenizer.from_pretrained(bge), AutoModel.from_pretrained(bge, dtype=torch.float16).cuda().eval()
word, token = (torch.load(Path(bge, f"{n}_linear.pt"), map_location="cuda", weights_only=True) for n in ("sparse", "colbert"))


@torch.inference_mode()
def encode(texts, size=64):
    """dense (n, d), word weights (n, vocabulary) sparse, token vectors (n, tokens, d) with zeros after the end"""
    dense, bags, vectors = [], [], []
    for i in range(0, len(texts), size):
        x = tok(texts[i:i + size], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda"); h = model(**x).last_hidden_state.float()
        dense.append(torch.nn.functional.normalize(h[:, 0], dim=-1)); w = torch.relu(h @ word["weight"].float().T + word["bias"].float()).squeeze(-1) * x["attention_mask"]
        w = w.masked_fill((x["input_ids"] < 4), 0); bags.append(torch.zeros(len(h), len(tok), device="cuda").scatter_reduce_(1, x["input_ids"], w, "amax"))
        v = torch.nn.functional.normalize(h[:, 1:] @ token["weight"].float().T + token["bias"].float(), dim=-1) * x["attention_mask"][:, 1:, None]; vectors.append(v)
    most = max(v.shape[1] for v in vectors); return torch.cat(dense), torch.cat([b.to_sparse() for b in bags]), torch.cat([torch.nn.functional.pad(v, (0, 0, 0, most - v.shape[1])) for v in vectors]).half()


def late(q, d):
    """mean over the question's tokens of the closest token of each fact"""
    rows = []
    for v in q:
        n = int((v.abs().sum(-1) > 0).sum()); rows.append(torch.cat([(v[:n] @ part.transpose(1, 2)).amax(-1).float().mean(-1) for part in d.split(256)]))
    return torch.stack(rows)


def embed(words, background): return dict(zip(words, encode_words(words)))
def encode_words(words): return encode(words, 256)[0].cpu().numpy().astype(np.float32)


SIZES, tables, start = (4, 8, 16, 24, 40), {}, time.time()
for name, stores in json.loads(Path(sets).read_text(encoding="utf-8")).items():
    if name == "lme": continue
    tally = {}
    for s in stores:
        ids = list(s["facts"]); at = {f: i for i, f in enumerate(ids)}; fd, fs, fv = encode(list(s["facts"].values())); qd, qs, qv = encode([q["q"] for q in s["questions"]])
        dense, sparse, tokens = qd @ fd.T, torch.sparse.mm(qs, fs.to_dense().T), late(qv, fv); near = fd @ fd.T
        scores = {"cosine": dense, "words": sparse, "tokens": tokens, "all three": .4 * dense + .2 * sparse + .4 * tokens, "cosine+tokens": dense + tokens}
        w = widen.Widener(embed); w._learn = lambda stored, lacking: w._vectors.update(embed(lacking, True)) if lacking else None
        texts = {i: s["facts"][f] for i, f in enumerate(ids)}
        w._bags = {}; vocab = sorted({t for x in texts.values() for t in widen.tokens(x) if widen.telling(t)}); w._vectors = embed(vocab, True)
        for n, q in enumerate(s["questions"]):
            if not q["gold"]: continue
            have = {at[f] for f in q["ids"]}; gold = {at[g] for g in q["gold"]}; seen = torch.zeros(len(ids), dtype=torch.bool, device="cuda"); seen[list(have)] = True
            best = sorted(range(len(q["ids"])), key=lambda i: -q["was"][i])[:5]; top = [at[q["ids"][i]] for i in best]
            here = {k: v[n] for k, v in scores.items()}
            for k in (1, 3): here[f"neighbours of the best {k}"] = near[top[:k]].amax(0)
            for a in (.5, 1.0): here[f"question + {a} best 3"] = torch.nn.functional.normalize(qd[n] + a * fd[top[:3]].mean(0), dim=-1) @ fd.T
            here["question tokens + best 1"] = tokens[n] + .5 * near[top[0]]
            for title, v in here.items():
                order = torch.argsort(v.masked_fill(seen, -9), descending=True)[:max(SIZES)].tolist()
                for k in SIZES:
                    t = tally.setdefault((title, k), [0, 0, 0]); got = have | set(order[:k]); t[0] += bool(got & gold) and not have & gold; t[1] += len((got - have) & gold); t[2] += k
            more = w.more(q["q"], texts, {at[f]: v for f, v in zip(q["ids"], q["was"])}, lambda words: embed(words, False)); got = have | set(more); t = tally.setdefault(("widen.py", 8), [0, 0, 0]); t[0] += bool(got & gold) and not have & gold; t[1] += len((got - have) & gold); t[2] += len(more)
            t = tally.setdefault(("pool", 0), [0, 0, 0]); t[0] += bool(have & gold); t[1] += len(have & gold); t[2] += len(have)
        print(name, s["store"], round(time.time() - start), "s", flush=True)
    tables[name] = {f"{t}|{k}": v for (t, k), v in tally.items()}; asked = sum(bool(q["gold"]) for s in stores for q in s["questions"])
    print("==", name, asked, "questions with evidence; the pool:", tally["pool", 0]); print("widen.py", tally["widen.py", 8])
    for title in dict.fromkeys(t for t, _ in tally if t not in ("pool", "widen.py")): print(f"{title:28s}", "  ".join(f"+{k}: {tally[title, k][0]} questions {tally[title, k][1]} evidence" for k in SIZES), flush=True)
Path(out).write_text(json.dumps(tables))
