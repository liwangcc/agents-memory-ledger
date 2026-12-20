"""One locked policy over two offline public retrieval archives. No training or service writes."""
from collections import Counter
import math
from pathlib import Path
import sys

import challenge as ch
from challenge import DEST, LOCK, PROFILE, PARENT, file_sha, load, save, require, fx, sc

AUDIT = sc.OUT / "keyword-audit"
SUMMARY = "74fab22760d1791cab43b61bbee5b5ab466c81d511e0a33d2d140484d60958ca"
COMPARISON = "be7a844f68c9be4548c4721604ded7ee6001cbf207cff8f388536618b7c2f164"
FIXTURES = "4c9bbd30c73efded1d2504279ae7cdf780c0f9a04ba17c6ea1d343898ebc4a9c"
TOKENIZER = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
sys.path.insert(0, str(AUDIT))
import public as archive
from agents_memory_ledger.engine.semantic import SemanticHolographicProvider as Engine, safe_to_show, secret_in
from agents_memory_ledger.engine.holographic.retrieval import FactRetriever
from evaluate_20261218 import evidence, fixtures, fingerprint


class PublicText:
    """Public flat text stores only. No private entities, links, previous turns or user DB."""
    def mentioned_entity_ids(self, query):
        return ()


def replay(query, facts, search, native, strict, params):
    # Only this query, current public store, own recorded retrieval and local model scores enter ranking.
    require(native["stages"]["judge"] == "ran", "unjudged row")
    first = native["first"]
    ptr = native["pointers"]
    shown = native["shown"]
    sparse = search(query, 5)
    require(set(sparse) <= strict.keys(), "BM25 scores missing")
    require(set(first + ptr + shown + sparse) <= facts.keys(), "unknown ID")
    require(len(set(shown)) == len(shown) <= 5 and set(ptr) <= set(first), "native receipt")
    retriever = FactRetriever(PublicText())
    allowed = {k for k in dict.fromkeys([*first, *sparse, *ptr]) if safe_to_show(facts[k]) and
               (k in native["base"] or retriever.names_fit(query, dict(content=facts[k], tags="keywords: " + k)))}
    eligible = Engine._asks(query) and not secret_in(query)
    ids, sources = ch.supplement(shown, ptr, first, [(k, strict[k]) for k in sparse], allowed, eligible, **params)
    require(ids[:len(shown)] == shown and len(set(ids)) == len(ids) <= 5, "prefix or cap")
    require(set(ids[len(shown):]) <= allowed and (eligible or shown == ids), "eligibility")
    return dict(ids=ids, sources=sources, remaining_pointers=[k for k in ptr if k not in ids],
                additional_pairs=len(sparse))


def score(suite, rows, outputs, prior, sizes, audit):
    """Only this stage uses labels and peer results to compare already fixed outputs."""
    given = audit["public"][suite]["caps"]
    rivals = {k: val["5"] for k, val in given.items() if k != "candidate"}
    rival = min(rivals, key=lambda k: (-rivals[k]["hit"], rivals[k]["extra"]))
    goal = ch.GOALS[suite]
    require((rivals[rival]["n"], rivals[rival]["hit"], rivals[rival]["extra"]) ==
            (goal["questions"], goal["hit"], goal["extra"]), "reference drift")
    arms = {"daily": prior, "challenge": {k: o["ids"] for k, o in outputs.items()},
            rival: {r["key"]: r["peers"][rival][:5] for r in rows}}
    metrics = {k: evidence(rows, ans, suite) for k, ans in arms.items()}
    require(metrics["daily"] == given["candidate"]["5"] and metrics[rival] == rivals[rival], "reference scores")
    unit = (lambda x: x.split("P", 1)[0]) if suite == "lme" else (lambda x: x)
    tokens, counts, gains, by_source = Counter(), Counter(), Counter(), Counter()
    for row in rows:
        k = row["key"]
        refs = set(row["targets"])
        if suite == "locomo" and not refs:
            continue
        for arm, ans in arms.items():
            tokens[arm] += sum(sizes[k][i] for i in ans[k])
        result = outputs[k]
        counts["pairs"] += result["additional_pairs"]
        counts["pointers"] += len(result["remaining_pointers"])
        counts["off_target_pointers"] += sum(unit(x) not in refs for x in result["remaining_pointers"])
        ids = [unit(i) for i in result["ids"]]
        by_source.update(result["sources"])
        old = any(unit(i) in refs for i in prior[k])
        new = any(i in refs for i in ids)
        peer = any(unit(i) in refs for i in arms[rival][k])
        counts["lost_daily"] += int(old and not new)
        counts["gained_daily"] += int(new and not old)
        counts["only_challenge"] += int(new and not peer)
        counts["only_reference"] += int(peer and not new)
        if new and not old:
            gains[result["sources"][next(i for i, v in enumerate(ids) if v in refs)]] += 1
    m = metrics["challenge"]
    require(m["n"] == goal["questions"] and m["bodies"] == m["found"] + m["extra"] == sum(by_source.values()),
            "body accounting")
    require(counts["lost_daily"] == 0 and m["hit"] - metrics["daily"]["hit"] == sum(gains.values()),
            "daily difference")
    require(counts["only_challenge"] - counts["only_reference"] == m["hit"] - goal["hit"], "paired difference")
    return dict(reference=rival, metrics=metrics, body_tokens=tokens, paired=counts, first_new_hit=gains,
                sources=by_source, budget_ok=m["extra"] <= goal["extra"], budget_remaining=goal["extra"] - m["extra"],
                hit_delta_vs_first=m["hit"] - goal["hit"])


def verify_or_save(path, data):
    if path.exists():
        require(load(path) == data, "result changed")
    else:
        save(path, data)


def run(temp, tokenizer_path):
    from tokenizers import Tokenizer
    require(__debug__, "do not use python -O")
    require(LOCK.is_file() and file_sha(sc.LOCK) == PARENT, "freeze required")
    frozen = load(LOCK)
    require(frozen["sources"] == ch.sources() and frozen["parent"] == PARENT and
            frozen["profile"] == PROFILE and frozen["goals"] == ch.GOALS, "policy drift")
    require({k: v for k, v in frozen.items() if k != "utc"} == ch.develop(), "invalid dev selection")
    require(file_sha(AUDIT / "summary.json") == SUMMARY and file_sha(sc.OUT / "comparison.json") == COMPARISON and
            file_sha(sc.OUT / "fixtures.json") == FIXTURES and file_sha(tokenizer_path) == TOKENIZER, "input drift")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    audit = load(AUDIT / "summary.json")
    comparison = load(sc.OUT / "comparison.json")
    groups = fixtures(temp / "ledger-eval-20261218/fixtures.json")
    results = {}
    for suite in ch.GOALS:
        rows = groups[suite]
        scores = sc.OUT / "evaluation" / PROFILE / (suite + ".json")
        require(file_sha(scores) == comparison["results_sha256"][scores.relative_to(sc.OUT).as_posix()], "logit drift")
        raw = load(scores)
        sig = raw["signature"]
        require(sig["inputs_sha256"] == fingerprint(rows) and sig["frozen_sha256"] == PARENT and
                sig["profile"] == PROFILE and sig["adapter_sha256"] == frozen["adapter"], "scores mismatch")
        outputs, prior, sizes = {}, {}, {}
        for name, part, docs, questions in archive.packs(temp, groups, [suite]):
            path = AUDIT / "public-rows" / f"{name}-{part}.json"
            require(file_sha(path) == audit["receipts"][path.relative_to(AUDIT).as_posix()], "trace drift")
            native = load(path)
            require(native["signature"]["docs"] == fingerprint(docs) and
                    native["signature"]["inputs"] == fingerprint(questions) and
                    native["signature"]["adapter"] == frozen["adapter"] and native["signature"]["cut"] == .5,
                    "native input mismatch")
            facts = {k: body for k, _, body, _ in docs}
            require(all(k == title and not kw for k, title, _, kw in docs), "unexpected metadata")
            search = fx.index(facts)
            lengths = {k: len(tokenizer.encode(txt, add_special_tokens=False).ids) for k, txt in facts.items()}
            for row in questions:
                k = row["key"]
                vals = raw["logits"][k]
                require(k not in outputs and len(vals) == len(row["docs"]) and all(math.isfinite(z) for z in vals),
                        "bad pool")
                require(all(d["doc"] == facts[d["key"]] for d in row["docs"]), "text mismatch")
                strict = {d["key"]: z for d, z in zip(row["docs"], vals, strict=True)}
                trace = native["rows"][k]
                outputs[k] = replay(row["q"], facts, search, trace, strict, frozen["params"])
                prior[k], sizes[k] = trace["shown"], lengths
        require(len(outputs) == len(rows), "missing outputs")
        results[suite] = dict(outputs=outputs, report=score(suite, rows, outputs, prior, sizes, audit))
    summary = dict(frozen_sha256=file_sha(LOCK), parent=PARENT, audit=SUMMARY, comparison=COMPARISON, tokenizer=TOKENIZER,
                   public={s: r["report"] for s, r in results.items()}, files={})
    for suite, obj in results.items():
        path = DEST / (suite + ".json")
        verify_or_save(path, dict(frozen_sha256=file_sha(LOCK), rows=obj["outputs"]))
        summary["files"][path.name] = file_sha(path)
    verify_or_save(DEST / "summary.json", summary)
    print("CHECKED", file_sha(DEST / "summary.json"))
    for suite, report in summary["public"].items():
        print(suite, report)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
