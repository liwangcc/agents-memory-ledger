"""Synthetic-only scenario isolation. Never opens a service, user database or agent log."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from importlib import metadata
import json
from pathlib import Path
import re

from scenario_data import WRITERS, documents, read_lines, validate
from scenario_keywords import B1, ROOT, SPEC, load, render, require, save
import task_recall as v2
from v4_data import file_sha

BENCH = ROOT / "benchmarks"
BGE = ROOT.parent / "hermes-optimization/vendor/models/bge-m3"


def inventory(extra=()):
    items, sources = defaultdict(list), {}

    def include(path, role, strings):
        key = (path.relative_to(ROOT) if path.is_relative_to(ROOT) else
               Path("recall-race") / path.relative_to(v2.RACE)).as_posix()
        index = len(sources)
        require(key not in sources, "duplicate protected source")
        count = 0
        for i, s in enumerate(strings):
            require(isinstance(s, str) and v2.norm(s), f"{key}: malformed entry {i}")
            items[s].append((index, i))
            count += 1
        require(count, f"{key}: empty protected source")
        sources[key] = dict(role=role, index=index, count=count, sha256=file_sha(path))

    def with_terms(text, terms):
        yield text
        if terms:
            yield text + "\nKeywords: " + ", ".join(terms)

    def fixture(data, facts="facts", queries="queries", field="text"):
        for f in data[facts]:
            yield from with_terms(f["content"], ([f["title"]] if f.get("title") else []) + f["keywords"])
        for q in data[queries]:
            yield q[field]

    for n in range(1, 31):
        path = v2.RACE / f"finetune/data/lib_{n:02}.json"
        lib = load(path)
        require(len(lib["facts"]) == 24 and len(lib["msgs"]) == 36, "replay size")
        include(path, "lib", [q for _, q, _ in lib["msgs"]] +
                [s for _, body, kw in lib["facts"] for s in with_terms(body, kw)])
    pack = v2.RACE / "pack"
    stores = pack / "stores.json"
    include(stores, "all_stores", (s for store in load(stores).values()
            for s in fixture(store, field="q")))
    base = sorted((pack / "base_rows").glob("*.jsonl"))
    require(base, "missing history rows")
    for path in base:
        include(path, "history", (json.loads(x)["q"] for x in path.read_bytes().splitlines()))
    path = v2.RACE / "round2/task_probe.json"
    probe = load(path)
    include(path, "task_probes", (r["q"] for r in probe["tasks"] + probe["none"]))
    path = v2.HERE.parent / "queries-20261209.json"
    include(path, "older_queries", (q for group in load(path).values() for _, q in group))
    for name in ("synthetic", "synthetic-two-hop", "synthetic-semantic", "real-tasks"):
        path = BENCH / (name + ".json")
        data = load(path)
        texts = fixture(data, "extra_facts", "tasks", "prompt") if name == "real-tasks" else fixture(data)
        include(path, "fictional_benchmark", texts)
    path = BENCH / "task-recall-dev.json"
    include(path, "service_tasks", (r[k] for r in load(path) for k in ("fact", "applies", "out_of_scope")))
    for folder in (v2.HERE, v2.HERE / "frozen", v2.REVIEWED):
        for name in ("codex", "qwen") + (("rows",) if folder != v2.HERE else ()):
            path = folder / (name + ".jsonl")
            include(path, "task_v2", (json.loads(line)[k] for line in path.read_bytes().splitlines() for k in v2.FIELDS))
    for name, path in [("v2", v2.REVIEWED / "rows.jsonl"), ("service", BENCH / "task-recall-dev.json")]:
        rows = [json.loads(line) for line in path.read_bytes().splitlines()] if name == "v2" else load(path)
        overlay = B1 / (name + "-keywords.jsonl")
        aliases = {e["id"]: e for e in map(json.loads, overlay.read_bytes().splitlines())}
        include(overlay, "aligned_documents", (render(r["fact"], aliases[r["id"]]) for r in rows))
    for name in ("labeling-standard-20261214.md", "supplement-spec-20261213.md", "scenario-v1/writer-spec.md",
                 "task-v2/QWEN.md"):
        path = v2.HERE.parent / name
        snippets = re.split(r"[\n|“”「」]", path.read_text("utf-8"))
        include(path, "instructions_and_examples", (x.strip() for x in snippets if len(v2.norm(x)) >= 6))
    for name in ("keeping-holdout.txt", "keeping-holdout-2026-12-07.txt", "keeping-statements.txt"):
        path = BENCH / name
        include(path, "keeping_test", (s.strip() for s in path.read_text("utf-8").splitlines() if v2.norm(s)))
    for path, digest in extra:
        include(path, "scenario_training", (s for r in read_lines(path, digest) for _, s in parts(r)))
    require(set(v2.external(v2.RACE)) <= items.keys(), "incomplete historical inventory")
    return items, sources


def parts(r):
    for q in r["queries"]:
        yield q["query_id"], q["text"]
    for f in r["facts"]:
        yield f["fact_id"], f["content"]
    for key, text in documents(r).items():
        yield key + "/doc", text


def lexical(texts, start):
    sizes, posting, exact = [], defaultdict(list), defaultdict(list)
    for i, text in enumerate(texts):
        g, key = v2.grams(text), v2.norm(text)
        if i >= start:
            counts = Counter(j for h in g for j in posting[h])
            for j in exact[key]:
                counts.setdefault(j, 0)
            for j, common in sorted(counts.items()):
                ratio = common / (len(g) + sizes[j] - common)
                if ratio >= .5 or j in exact[key]:
                    yield i, j, "exact" if j in exact[key] else "jaccard", ratio
        sizes.append(len(g))
        exact[key].append(i)
        for h in g:
            posting[h].append(i)


def model_files(base):
    files = sorted(p for p in base.rglob("*") if p.is_file() and p.suffix in {".bin", ".json", ".model", ".safetensors"})
    require((base / "pytorch_model.bin") in files and (base / "tokenizer.json") in files, "BGE-M3 required")
    return {p.relative_to(base).as_posix(): file_sha(p) for p in files}


def semantic(texts, start, model, metadata_out):
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    torch.manual_seed(0)
    encoder = SentenceTransformer(str(model.resolve()), local_files_only=True, device="cuda")
    vectors = encoder.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    require(vectors.shape == (len(texts), 1024) and np.isfinite(vectors).all()
            and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5), "invalid embeddings")
    metadata_out.update(batch=32, dimensions=1024, device=torch.cuda.get_device_name(), seed=0, normalized=True,
                        versions={n: metadata.version(n) for n in ("torch", "sentence-transformers", "numpy")},
                        model=model_files(model), vectors_sha256=v2.sha(vectors.tobytes()))
    for first in range(start, len(texts), 128):
        sim = vectors[first:first+128] @ vectors.T
        for i, j in zip(*np.nonzero(sim >= .93), strict=True):
            if first + i > j:
                yield first + int(i), int(j), "cosine", float(sim[i, j])


def isolate(rows, inputs, model=None, extra=()):
    protected, sources = inventory(extra)
    texts, refs = [], []
    for text in sorted(protected):
        texts.append(text)
        refs.append((None, protected[text]))
    start = len(texts)
    for row in rows:
        for field, text in parts(row):
            refs.append((row["scenario_id"], field))
            texts.append(text)
    findings, blocked, encoding = [], set(), {}
    for channel in [lexical(texts, start)] + ([semantic(texts, start, model, encoding)] if model else []):
        for i, j, reason, value in channel:
            a, b = refs[i], refs[j]
            if a[0] == b[0]:
                continue
            findings.append(dict(left=a, right=b, channel=reason, similarity=value))
            blocked.add(a[0])
            if b[0]:
                blocked.add(b[0])
    return dict(version="scenario-v1", script_sha256=file_sha(Path(__file__)), inputs=inputs, sources=sources,
                protected_unique=start, compared=len(texts)-start, protected_extra=[d for _, d in extra],
                text_sha256=v2.sha(v2.lines(texts)), lexical_threshold=.50, cosine_threshold=.93, bge=encoding,
                findings=findings, quarantine=sorted(blocked), passed=bool(encoding) and not findings)


def verify_isolation(path, expected, inputs, model, extra=()):
    require(file_sha(path) == expected, "changed isolation report")
    report = load(path)
    require(report["passed"] and not report["findings"] and not report["quarantine"]
            and report["inputs"] == inputs and report["script_sha256"] == file_sha(Path(__file__))
            and report["bge"]["model"] == model_files(model)
            and report["sources"] == inventory(extra)[1] and report["protected_extra"] == [d for _, d in extra],
            "incomplete or stale isolation")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bge", type=Path, default=BGE)
    p.add_argument("--lexical-only", action="store_true")
    p.add_argument("--protect", nargs=2, action="append", default=[])
    for k in (*WRITERS, "blind"):
        p.add_argument("--" + k, nargs=2, metavar=("PATH", "SHA256"))
    args = p.parse_args()
    sources, rows = {}, []
    names = ["blind"] if args.blind else list(WRITERS)
    if args.blind:
        require(not args.gemini and not args.gpt and not args.out.resolve().is_relative_to(ROOT)
                and not Path(args.blind[0]).resolve().is_relative_to(ROOT), "private inputs and output required")
    for name in names:
        arg = getattr(args, name)
        require(arg, f"missing {name}")
        path, sources[name] = Path(arg[0]), arg[1]
        items = list(read_lines(path, sources[name]))
        if name == "blind":
            validate(items, "blind")
        else:
            validate(items, "sealed", name, complete=True)
        rows.extend(items)
    extra = [(Path(path), digest) for path, digest in args.protect]
    report = isolate(rows, sources, None if args.lexical_only else args.bge, extra)
    save(args.out, report)
    print(file_sha(args.out), "protected", report["protected_unique"], "checked", report["compared"],
          "quarantined", len(report["quarantine"]), "complete_pass", report["passed"])


if __name__ == "__main__":
    main()
