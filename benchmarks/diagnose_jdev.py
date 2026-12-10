"""Replay the two frozen v4 recall arms on J-dev and match the baseline noise count."""

import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np

import judge

rule = judge.rule
RUN = judge.ROOT / "training/runs/judge-q3r-0.6b-20261209-1"
ARCHIVE = RUN / "results/J-dev-20261209-101453.json"
CAP, TAU = 7, 0.55


def dev_rows(race):
    """Select IDs from the two dev shards before joining shared input stores/vectors."""
    pack = race / "pack"
    stores = judge.load(pack / "stores.json")
    index = judge.load(pack / "vectors_index.json")
    with np.load(pack / "vectors.npz") as arrays:
        fact_vec, query_vec = arrays["F_ct"], arrays["Q"]
    query_pos = {tuple(key): i for i, key in enumerate(index["queries"])}
    rows = []
    for shard in ("household_dev", "synthetic_zh"):
        base_path = pack / f"base_rows/provenance_{shard}_kwall_off.jsonl"
        inv_path = race / f"vs-official/rows/kw/provenance_{shard}_coff_kwall_on.jsonl"
        bases = {judge.rid(b): b for b in map(json.loads, base_path.read_bytes().splitlines())}
        ids = {judge.rid(b) for b in map(json.loads, inv_path.read_bytes().splitlines())}
        assert ids == bases.keys()
        for store_id in (("household/en", "household/ru", "household/zh") if shard == "household_dev" else (shard,)):
            store = stores[store_id]
            facts = store["facts"]
            positions = [i for i, (sid, _) in enumerate(index["facts"]) if sid == store_id]
            assert [index["facts"][i][1] for i in positions] == [f["key"] for f in facts]
            matrix = fact_vec[positions]
            by_key = {f["key"]: i for i, f in enumerate(facts)}
            for q in store["queries"]:
                key = judge.rid(q)
                if key not in ids:
                    continue
                b = bases[key]
                assert b["set"] == "synthetic_zh" or b["split"] == "dev"
                base = b["keys"]
                ask = bool(q["worth_asking"] and not q["greeting"])
                cosine = matrix @ query_vec[query_pos[tuple(key.split("|"))]]
                order = np.argsort(-cosine)
                ranks = np.argsort(order)
                candidates = list(dict.fromkeys([*base, *([facts[i]["key"] for i in order[:10]] if ask else [])]))
                docs = []
                for k in candidates:
                    i = by_key[k]
                    f = facts[i]
                    sources = b["sources"].get(str(f["fact_id"]), [])
                    doc = f["content"] + ("\nKeywords: " + ", ".join(f["keywords"]) if f["keywords"] else "")
                    docs.append(dict(key=k, doc=doc, sources=sources, words="words" in sources,
                                     rank=int(ranks[i]), cos=float(cosine[i]),
                                     addable=k not in q["names_refuse"] and f["recallable"]))
                rows.append(dict(key=key, group="dev", q=q["q"], kind=b["kind"], slice=b["slice"],
                                 base=base, ask=ask, targets=b["targets"], docs=docs))
    assert len({r["key"] for r in rows}) == len(rows) == 258
    assert sum(bool(r["targets"]) for r in rows) == 135
    return rows


def score(rows, base, adapter, name):
    read = judge.scorer(base, adapter, unmerged=True)
    for row in rows:
        docs = row["docs"]
        scores = read(row["q"], [d["doc"] for d in docs])
        if not np.isfinite(scores).all():
            raise ValueError(row["key"])
        for d, s in zip(docs, scores, strict=True):
            d[name] = s
    del read
    gc.collect()
    judge.torch.cuda.empty_cache()


def gate(row, d):
    if d["key"] in row["base"]:
        return "base_keep", rule.KEEP
    if not row["ask"] or not d["addable"]:
        return "blocked", None
    if len(row["base"]) < CAP and d["rank"] == 0 and d["cos"] >= TAU:
        return "closest_keep", rule.KEEP
    return "add", rule.ADD


def log_odds(p):
    return math.log(p / (1 - p))


def terms(d, arm):
    return dict(strict=rule._STRICT * d[arm], words=rule._WORDS * d["words"],
                closest=rule._CLOSEST * (d["rank"] == 0))


def display(row, arm, bias):
    # Adding the same offset to the weighted strict logit shifts only the intercept.
    shift = (bias - rule._BIAS) / rule._STRICT
    docs = row["docs"]
    facts = [dict(fact_id=d["key"], strict=d[arm] + shift, rank=d["rank"], cos=d["cos"]) for d in docs]
    words = {d["key"] for d in docs if d["words"]}
    allowed = {d["key"] for d in docs if d["addable"]}
    full, pointers = rule.decide(facts, row["base"], words, row["ask"], TAU, CAP, allowed.__contains__)
    return dict(full=full, pointers=pointers)


def evaluate(rows, arm, bias):
    outputs = {r["key"]: display(r, arm, bias) for r in rows}
    metrics = judge.metrics(rows, {k: v["full"] for k, v in outputs.items()})
    return outputs, metrics


def matching_band(rows, wanted):
    """Noise starts at the first eligible candidate's crossing on each empty row."""
    first, all_starts = [], set()
    for row in rows:
        starts = []
        for d in row["docs"]:
            _, cutoff = gate(row, d)
            if cutoff is not None:
                starts.append(log_odds(cutoff) - sum(terms(d, "student").values()))
        all_starts.update(starts)
        if not row["targets"] and starts:
            first.append(min(starts))
    first.sort()
    low, high = first[wanted - 1:wanted + 1]
    if low == high:
        raise ValueError(f"Tied crossings skip {wanted} noise rows at bias {low}")
    edges = sorted({low, high, *(x for x in all_starts if low < x < high)})
    bands = []
    for lo, hi in zip(edges, edges[1:]):
        _, m = evaluate(rows, "student", (lo + hi) / 2)
        assert m["noise_rows"] == wanted
        bands.append(dict(low=lo, high=hi, hit5=m["hit5"]))
    return low, high, bands


def target_states(row, output):
    pool = {d["key"] for d in row["docs"]}
    return {k: ("full" if k in output["full"] else "pointer" if k in output["pointers"] else
                "candidate_hidden" if k in pool else "outside_candidates") for k in row["targets"]}


def noise_fact(row, d, arm):
    branch, cutoff = gate(row, d)
    components = terms(d, arm)
    score = sum(components.values()) + rule._BIAS
    threshold = log_odds(cutoff)
    return dict(fact=d["key"], sources=d["sources"], rank=d["rank"], cos=d["cos"], gate=branch,
                threshold=cutoff, raw_strict=d[arm], bias=rule._BIAS, terms=components,
                probability=1 / (1 + math.exp(-score)), margin=score - threshold,
                necessary_terms=[k for k, v in components.items() if score - v < threshold <= score],
                strict_and_bias_sufficient=components["strict"] + rule._BIAS >= threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--race", type=Path, default=judge.ROOT.parent / "hermes-optimization/memory/recall-race")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output exists: {args.output}")
    judge.check_base(args.base)
    manifest = judge.load(RUN / "manifest.json")
    assert judge.file_sha(RUN / "adapter_model.safetensors") == manifest["adapter_sha256"]
    archive = judge.load(ARCHIVE)
    assert judge.file_sha(Path(rule.__file__)) == archive["rule_sha256"]
    rows = dev_rows(args.race)
    results, outputs = {}, {}
    for arm, adapter, ref in (("legacy", judge.ROOT / "models/recall-lora", "0.6B-recall-lora"),
                              ("student", RUN, "student")):
        score(rows, args.base, adapter, arm)
        outputs[arm], results[arm] = evaluate(rows, arm, rule._BIAS)
        assert results[arm] == archive[ref]["metrics"], (arm, results[arm], archive[ref]["metrics"])
        print(arm, results[arm], flush=True)
    wanted = results["legacy"]["noise_rows"]
    low, high, bands = matching_band(rows, wanted)
    midpoint = (low + high) / 2
    outputs["matched"], results["matched"] = evaluate(rows, "student", midpoint)
    assert results["matched"]["noise_rows"] == wanted
    print("matched", midpoint, results["matched"], flush=True)
    cases = []
    for r in rows:
        item = {k: r[k] for k in ("key", "kind", "slice", "ask", "targets")}
        item["candidates"] = [d["key"] for d in r["docs"]]
        item["base"] = r["base"]
        for arm in outputs:
            out = outputs[arm][r["key"]]
            item[arm] = dict(**out, targets=target_states(r, out))
        if not r["targets"]:
            shown = set(item["legacy"]["full"]) | set(item["student"]["full"])
            if shown:
                item["query"] = r["q"]
            # Both models' evidence for every displayed noise fact, including the rejected side.
            item["noise_evidence"] = {arm: [noise_fact(r, d, arm) for d in r["docs"] if d["key"] in shown]
                                      for arm in ("legacy", "student")}
        cases.append(item)
    report = dict(split="J-dev", rule_sha256=archive["rule_sha256"], base_sha256=judge.BASE_SHA,
                  adapter_sha256=dict(legacy=judge.LEGACY_SHA, student=manifest["adapter_sha256"]),
                  strict=rule._STRICT, words=rule._WORDS, closest=rule._CLOSEST, bias=rule._BIAS,
                  add=rule.ADD, keep=rule.KEEP, cap=CAP, tau=TAU, metrics=results,
                  matched_bias=dict(target_noise=wanted, lower_inclusive=low, upper_exclusive=high,
                                    midpoint=midpoint, hit5_subintervals=bands),
                  pointers="judge.py strict-only replay: cosine fallback; generic not called", rows=cases)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
