"""Count-only protection for new-20261218. No evaluation texts or absolute paths in receipts."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import new_recall as new
import scenario_isolate as old
from scenario_keywords import ROOT, load, require, save
from task_recall import RACE, lines, norm, sha
from v4_data import file_sha


def fixture(groups):
    for group in groups:
        for f in group["facts"]:
            yield f["content"]
            if f.get("keywords"):
                terms = ([f["title"]] if f.get("title") else []) + f["keywords"]
                yield f["content"] + "\nKeywords: " + ", ".join(terms)
        for q in group["queries"]:
            yield q["text"]


def inventory(acceptance, locomo, lme, pmb):
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmarks")]
    import lme_cases
    import locomo_local

    from agents_memory_ledger import keeping

    sealed = new.B2 / "sealed"
    reg = new.prior()["inputs"]["registration"]
    require(file_sha(sealed / "manifest.json") == reg["seal"], "changed B2 seal")
    items, sources = old.inventory([(sealed / "rows.jsonl", load(sealed / "manifest.json")["files"]["rows.jsonl"])])

    def include(path, texts, name=None, role="evaluation", expected=None):
        key = name or path.relative_to(ROOT).as_posix()
        digest = file_sha(path)
        require(key not in sources and (expected is None or digest == expected), f"bad source {key}")
        count = 0
        for text in texts:
            if norm(text):
                items[text].append((len(sources), count))
                count += 1
        require(count, f"empty source {key}")
        sources[key] = {"index": len(sources), "count": count, "role": role, "sha256": digest}

    for stem in (
        "sentences",
        "sentences-dedup-20261209",
        "paired-20261209",
        "corrections",
        "supplement-20261209-gpt",
        "supplement-20261209-qwen",
    ):
        path = ROOT / f"training/keeping/{stem}.jsonl"
        include(path, (json.loads(line)["text"] for line in path.read_bytes().splitlines()), role="keeping_training")
    results = ROOT / "results"
    for stem in ("challenge", "controls"):
        path = results / f"recall-followup-20261214/{stem}.json"
        include(path, fixture([load(path)]))
    path = results / "midpoint-validation-20261214/fixtures.json"
    include(path, fixture(load(path)))
    time = results / "time-fidelity-20261215"
    path = time / "rehearsal.json"
    include(path, fixture(load(path)["groups"]))
    path = time / "probes.json"
    probes = load(path)
    include(path, (r[k] for r in probes["tool"] + probes["since"] for k in ("content", "ask") if k in r))
    for n in (1, 2):
        path = acceptance / f"recall-acceptance-{n}/R-A{n}.json"
        reg = load(results / f"recall-acceptance-2026121{5 + n}/plan.json")["set"]
        include(path, fixture(load(path)["workspaces"]), f"R-A{n}", expected=reg["sha256"])
        path = acceptance / f"time-acceptance-{n}.json"
        reg = load(time / "plan.json")["sets"][f"T-A{n}"]
        include(path, fixture(load(path)["groups"]), f"T-A{n}", expected=reg["sha256"])
    for n in range(1, 7):
        path = acceptance / ("keeping-acceptance" + (f"-{n}" if n > 1 else "") + ".txt")
        groups = keeping.messages(path.read_text("utf-8"))
        include(path, (s for g in groups for msg in g for s in (keeping.written(msg), *keeping.pieces(msg))), f"K-A{n}")
    path = RACE.parent / "eval/facts.json"
    include(path, (r["content"] for r in load(path)), "memory/eval/facts")
    path = RACE.parent / "eval/queries.json"
    include(path, (r["query"] for r in load(path)["queries"]), "memory/eval/queries")
    path = pmb / "beliefs.seed.json"
    include(path, (r["content"] for r in load(path)), "PMB/beliefs")
    path = pmb / "retrieval.cases.json"
    include(path, (r["query"] for r in load(path)), "PMB/retrieval")
    path = pmb / "session-retrieval.cases.json"
    include(path, (t["userMessage"] for c in load(path) for t in c["turns"]), "PMB/session")
    include(locomo, fixture(locomo_local.prepare(sample) for sample in load(locomo)), "LoCoMo")
    cases = lme_cases.cases(lme)
    include(
        lme, (s for c in cases for s in (c["q"], *c["facts"].values())), "LongMemEval-S/102", expected=lme_cases.SHA
    )
    return items, sources


def protocol_matches(texts, start):
    """EVAL-PROTOCOL §15. Index only the new side to bound postings for long histories."""
    sys.path[:0] = [str(ROOT / "benchmarks"), str(ROOT / "results/time-fidelity-20261215")]
    import dedupe
    import near_twins

    for grams, method, threshold in ((near_twins.grams, "letters3", 0.5), (dedupe.grams, "chars5", 0.6)):
        posting, sizes = defaultdict(list), {}
        for j in range(len(texts) - 1, -1, -1):
            own = grams(texts[j])
            for i, shared in sorted(Counter(i for g in own for i in posting.get(g, ())).items()):
                ratio = shared / (len(own) + sizes[i] - shared)
                if ratio >= threshold:
                    yield i, j, method, ratio
            if j >= start:
                sizes[j] = len(own)
                for g in own:
                    posting[g].append(j)


def isolate(rows, inputs, protected, sources, model):
    texts = sorted(protected)
    start = len(texts)
    refs = []
    for r in rows:
        for field, text in new.parts(r):
            texts.append(text)
            refs.append((r["id"], field))
    hits, blocked, encoding = [], set(), {}
    print("protected", start, "checked", len(refs), flush=True)
    for channel in (
        old.lexical(texts, start),
        protocol_matches(texts, start),
        old.semantic(texts, start, model, encoding),
    ):
        for i, j, method, score in channel:
            left = refs[i - start]
            if j < start:
                right = {"sources": sorted({k for k, _ in protected[texts[j]]})}
            else:
                other = refs[j - start]
                if left[0] == other[0]:
                    continue
                right = {"group": other}
                blocked.add(other[0])
            hits.append({"left": left, "right": right, "method": method, "score": score})
            blocked.add(left[0])
        print("cumulative hits", len(hits), "quarantined", len(blocked), flush=True)
    require(encoding, "missing BGE check")
    return {
        "inputs": inputs,
        "sources": sources,
        "protected_unique": start,
        "compared": len(refs),
        "texts_sha256": sha(lines(texts)),
        "bge": encoding,
        "jaccard": 0.50,
        "cosine": 0.93,
        "letters3": 0.5,
        "chars5": 0.6,
        "findings": hits,
        "quarantine": sorted(blocked),
        "scripts": {p.name: file_sha(p) for p in (Path(__file__), Path(old.__file__), Path(new.__file__))},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("acceptance", "locomo", "lme", "pmb", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    rows, _, inputs = new.drafts()
    report = isolate(rows, inputs, *inventory(args.acceptance, args.locomo, args.lme, args.pmb), old.BGE)
    save(args.out, report)
    print(file_sha(args.out))
