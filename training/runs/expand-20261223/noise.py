"""The service widening its own search (results/pipeline-20261219, "keys + table") on every LoCoMo question, the unanswerable ones too, over what the INT8 wide pool
really read on 2026-12-20. Offline: the added facts are read by the same bare INT8 2B, then the product's display rule is applied to both pools.
    python noise.py build <locomo10.json> <work>      here: work/pairs.json, the added pairs in the sidecar's own prompt
    python noise.py product <locomo10.json> <work>      here: the same questions through the product's widen.py; work/product.json, work/pairs-product.json (pairs nobody has read)
    python noise.py score <work> <base> <instinct.py's folder> [-product]      the 3080; work/scores.json, work/scores-product.json
    python noise.py report <work> [what to take off an added pair's reading]      here"""
import json, math, random, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; GAP, FLOOR = 3.0, -2.5
READ = ROOT / "training/runs/sidecar-20261220/work/int8"


def build(data, work):
    import ast
    sys.path[:0] = [str(ROOT / "training/runs/pipeline-20261219"), str(ROOT / "benchmarks"), str(ROOT / "src")]
    import expand, locomo_local
    source = ast.parse((ROOT / "src/agents_memory_ledger/engine/semantic/managed_server.py").read_text(encoding="utf-8"))
    const = {n.targets[0].id: ast.literal_eval(n.value) for n in source.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("_JUDGE_HEAD", "_JUDGE_TAIL", "_JUDGE_READINGS")}
    pairs, meta = [], {}
    for i, sample in enumerate(json.loads(Path(data).read_bytes())):
        fixture = locomo_local.prepare(sample); facts = {f["id"]: f["content"] for f in fixture["facts"]}; store = expand.Store(dict(facts=facts)); got = json.loads((READ / f"locomo-{i}.json").read_text(encoding="utf-8"))
        for q in fixture["queries"]:
            key = f"{i}/{q['id']}"; read = {k.split("|")[1]: v for k, v in got[key]["read"]}; best = sorted(read, key=lambda k: -read[k])
            keys = store.keys(q["text"], best[:5], set(read), 3, 10); table = store.table(q["text"], set(read), 10, (.70, 5))
            meta[key] = dict(gold=q["gold"], category=q["category"], read=read, keys=keys, table=table)
            pairs += [[f"{key}|{k}", f"{const['_JUDGE_HEAD']}<Instruct>: {const['_JUDGE_READINGS']['strict']}\n<Query>: {q['text']}\n<Document>: {facts[k]}{const['_JUDGE_TAIL']}"] for k in dict.fromkeys(keys + table)]
            if len(pairs) % 40 == 0: pairs.append([f"check|{key}|{best[0]}", f"{const['_JUDGE_HEAD']}<Instruct>: {const['_JUDGE_READINGS']['strict']}\n<Query>: {q['text']}\n<Document>: {facts[best[0]]}{const['_JUDGE_TAIL']}"])
    Path(work, "pairs.json").write_text(json.dumps(pairs, ensure_ascii=False), encoding="utf-8"); Path(work, "meta.json").write_text(json.dumps(meta), encoding="utf-8"); print(len(meta), "questions", len(pairs), "pairs, checks", sum(p[0].startswith("check") for p in pairs))


def product(data, work):
    import ast
    import numpy as np
    sys.path[:0] = [str(ROOT / "benchmarks"), str(ROOT / "src")]
    import locomo_local
    from agents_memory_ledger import host  # noqa: F401 - sets the engine up
    from agents_memory_ledger.engine.semantic import widen
    source = ast.parse((ROOT / "src/agents_memory_ledger/engine/semantic/managed_server.py").read_text(encoding="utf-8"))
    const = {n.targets[0].id: ast.literal_eval(n.value) for n in source.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("_JUDGE_HEAD", "_JUDGE_TAIL", "_JUDGE_READINGS")}
    saved = np.load(ROOT / "training/runs/pipeline-20261219/work/vectors-words.npz"); table = dict(zip(saved["words"].tolist(), saved["vectors"])); unknown = set()

    def embed(words):
        unknown.update(w for w in words if w not in table); return {w: table.get(w, np.zeros(1024, np.float32)) for w in words}
    have = json.loads(Path(work, "scores.json").read_text(encoding="utf-8")); meta = json.loads(Path(work, "meta.json").read_text(encoding="utf-8")); added, pairs = {}, []
    for i, sample in enumerate(json.loads(Path(data).read_bytes())):
        fixture = locomo_local.prepare(sample); facts = {f["id"]: f["content"] for f in fixture["facts"]}; w = widen.Widener(embed); w._vectors = embed(sorted({t for v in facts.values() for t in widen.tokens(v) if widen.telling(t)}))
        for q in fixture["queries"]:
            key = f"{i}/{q['id']}"; added[key] = w.more(q["text"], facts, meta[key]["read"], embed)
            pairs += [[f"{key}|{k}", f"{const['_JUDGE_HEAD']}<Instruct>: {const['_JUDGE_READINGS']['strict']}\n<Query>: {q['text']}\n<Document>: {facts[k]}{const['_JUDGE_TAIL']}"] for k in added[key] if f"{key}|{k}" not in have]
    Path(work, "product.json").write_text(json.dumps(added), encoding="utf-8"); Path(work, "pairs-product.json").write_text(json.dumps(pairs, ensure_ascii=False), encoding="utf-8")
    same = sum(len(set(v) & set(meta[k]["keys"] + meta[k]["table"])) for k, v in added.items()); print(len(added), "questions,", sum(map(len, added.values())), "facts added,", same, "of them by the experiment too,", len(pairs), "pairs to read, words without a vector", len(unknown))


def score(work, base, sidecar, which=""):
    sys.path.insert(0, sidecar); import instinct, torch
    pairs = json.loads(Path(work, f"pairs{which}.json").read_text(encoding="utf-8")); model, tok = instinct._load(base)
    names = [n for n, m in model.named_modules() if n.startswith("model.layers.") and isinstance(m, torch.nn.Linear) and m.out_features >= 128]; assert len(names) == 150
    for n in names: model.set_submodule(n, instinct.Int8Linear(model.get_submodule(n)))
    tok, net, yes, no, dev = instinct._compact(model, tok, [2083, 9405]); order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1])); out, start = {}, time.monotonic()
    with torch.inference_mode():
        for at in range(0, len(order), 24):
            part = order[at:at + 24]; z = net(**tok([pairs[i][1] for i in part], return_tensors="pt", padding=True, add_special_tokens=False).to(dev), use_cache=False, logits_to_keep=1).logits[:, -1].float()
            out.update((pairs[i][0], v) for i, v in zip(part, (z[:, yes] - z[:, no]).tolist()))
    Path(work, f"scores{which}.json").write_text(json.dumps(out)); print(len(out), "pairs", round(time.monotonic() - start), "s")


def rule(scores):
    best = sorted(scores, key=lambda k: -scores[k]); return [k for k in best if scores[k] >= FLOOR and scores[k] >= scores[best[0]] - GAP][:5]


def report(work, off="0"):
    meta, got = (json.loads(Path(work, n).read_text(encoding="utf-8")) for n in ("meta.json", "scores.json")); off, arms = float(off), [("as it is", ()), ("keys", ("keys",)), ("table", ("table",)), ("both", ("keys", "table"))]
    if Path(work, "scores-product.json").exists():
        got |= json.loads(Path(work, "scores-product.json").read_text(encoding="utf-8")); arms.append(("product", ("product",)))
        for k, v in json.loads(Path(work, "product.json").read_text(encoding="utf-8")).items(): meta[k]["product"] = v
    gaps = [abs(v - meta[k.split("|")[1]]["read"][k.split("|")[2]]) for k, v in got.items() if k.startswith("check")]; print("same pairs as the sidecar read:", len(gaps), "largest gap", max(gaps), "mean", round(sum(gaps) / len(gaps), 3))
    groups = dict(answerable=lambda m: bool(m["gold"]), adversarial=lambda m: m["category"] == 5, other=lambda m: not m["gold"] and m["category"] != 5); shown = {}
    for name, parts in arms:
        shown[name] = {k: rule(m["read"] | {x: got[f"{k}|{x}"] - off for p in parts for x in m[p]}) for k, m in meta.items()}
        for g, of in groups.items():
            ks = [k for k in meta if of(meta[k])]; s = shown[name]; line = f"{name:9s} {g:12s} {len(ks)} questions: "
            if g == "answerable": line += f"hit {sum(bool(set(meta[k]['gold']) & set(s[k])) for k in ks)}, all {sum(set(meta[k]['gold']) <= set(s[k]) for k in ks)}, others shown {sum(len(set(s[k]) - set(meta[k]['gold'])) for k in ks)}"
            else: line += f"shown {sum(len(s[k]) for k in ks)}, nothing shown {sum(not s[k] for k in ks)}"
            more = sum(len(dict.fromkeys(x for p in parts for x in meta[k][p])) for k in ks) / len(ks); print(line + f", read {more:.1f} more | changed {sum(s[k] != shown['as it is'][k] for k in ks)}")
    a, b = shown["as it is"], shown[arms[-1][0]]; ks = [k for k in meta if meta[k]["gold"]]; win, lose = (sum(bool(set(meta[k]["gold"]) & set(x[k])) and not set(meta[k]["gold"]) & set(y[k]) for k in ks) for x, y in ((b, a), (a, b)))
    print(f"{arms[-1][0]} against as it is: {win} questions gained, {lose} lost, p {2 * sum(math.comb(win + lose, i) for i in range(min(win, lose) + 1)) / 2 ** (win + lose):.5f}")


if __name__ == "__main__": dict(build=build, product=product, score=score, report=report)[sys.argv[1]](*sys.argv[2:])
