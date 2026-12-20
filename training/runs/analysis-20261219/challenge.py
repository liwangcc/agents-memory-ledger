"""Offline, append-only recall experiment. Freeze on J/S development data before replay."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import math
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "src"), str(ROOT / "benchmarks")]
import score_20261218 as sc
import profile_replay
import fixtures_20261218 as fx
from scenario_keywords import load, save, require
from v4_data import file_sha

PROFILE = "instinct-2b-bf16"
PARENT = "0c368aec8a252e527c92e63e6a90c70eab5ab7f198459a093b5b300cbc25af55"
DEST = ROOT / "results/recall-challenge-20261219"
LOCK = DEST / "verified.json"
# External reference values only affect reporting and the per-query dev noise ceiling.
GOALS = {"locomo": dict(questions=1527, hit=1265, extra=6162),
         "lme": dict(questions=102, hit=72, extra=368)}
FLOORS = (.001, .005, .02, .05, .16, .50)
POLICY = sc.policy


def supplement(shown, pointers, first, lexical, allowed, ask, floor, weak_limit):
    """The only decision function. Takes ranked IDs, (ID, strict) pairs and eligibility, never labels."""
    out = list(dict.fromkeys(shown))[:5]
    origins = ["native"] * len(out)
    if not ask or len(out) == 5:
        return out, origins
    for k in pointers:
        if k not in out and k in allowed:
            out.append(k)
            origins.append("pointer")
            if len(out) == 5:
                return out, origins
    one = {k: i for i, k in enumerate(first, 1) if k in allowed}
    lex = {k: i for i, (k, _) in enumerate(lexical, 1) if k in allowed}
    # BM25 indicates lexical retrieval alone. No invented cosine rank for these documents.
    p = {k: POLICY.rule.probability(s, True, False) for k, s in lexical if k in allowed}
    if not out and max(p.values(), default=0.0) < floor:
        return [], []
    candidates = dict.fromkeys([*one, *lex])

    def weight(k):
        return ((1 / (3 + one[k]) if k in one else 0) +
                (1 / (3 + lex[k]) if k in lex else 0) + .5 * p.get(k, 0.0))

    for k in sorted(candidates, key=weight, reverse=True):
        if k in out:
            continue
        agreed = k in one and k in lex
        strong = p.get(k, 0.0) >= .16
        if len(out) >= weak_limit and not (agreed or strong):
            continue
        if k not in one and p[k] < floor:
            continue
        out.append(k)
        origins.append("both" if agreed else "bm25" if k in lex else "first")
        if len(out) == 5:
            break
    return out, origins


def dev_inputs(row, scores):
    docs = row["docs"]
    require(len(docs) == len(scores) and all(math.isfinite(v) for v in scores), "bad dev scores")
    by_id = {d["key"]: v for d, v in zip(docs, scores, strict=True)}
    require(len(by_id) == len(docs), "duplicate dev key")
    with POLICY.threshold(.50):
        full, pointers = POLICY.decide(row, scores)
    eligible = {d["key"] for d in docs if d["key"] in row["base"] or row["ask"] and d["addable"]}
    nearest = sorted((d for d in docs if d["rank"] is not None and d["rank"] < 5), key=lambda d: d["rank"])
    first = list(dict.fromkeys([*row["base"], *(d["key"] for d in nearest)]))
    # Dev has only the existing shortlist. There is no full-store BM25 or dynamic hop-two replay here.
    facts = {d["key"]: d["doc"] for d in docs}
    sparse = fx.index(facts)(row["q"], 5) if facts else []
    return dict(shown=full[:5], pointers=pointers, first=first, lexical=[(k, by_id[k]) for k in sparse],
                allowed=eligible, ask=row["ask"])


def measure(data, params):
    totals = Counter()
    for _, args, refs in data:
        out = args["shown"] if params is None else supplement(**args, **params)[0]
        hit = len(refs.intersection(out))
        totals.update(n=1, answerable=int(bool(refs)), targets=len(refs), hit=int(hit > 0),
                      all=int(hit > 0 and hit == len(refs)), found=hit, bodies=len(out),
                      extra=len(out) - hit, empty=int(not refs), noise_rows=int(not refs and bool(out)))
    return dict(totals)


def choose(data):
    grid = [dict(floor=f, weak_limit=w) for f in FLOORS for w in range(1, 6)]
    results = [dict(params=p, scores={g: measure(rows, p) for g, rows in data.items()}) for p in grid]
    feasible = [r for r in results if all(m["extra"] * target["questions"] <= target["extra"] * m["n"]
                                          for target in GOALS.values() for m in r["scores"].values())]
    require(feasible, "no feasible dev candidate")

    def order(item):
        groups = list(item["scores"].values())
        recall = [-sum(m[k] / m[den] for m in groups)
                  for k, den in (("hit", "answerable"), ("all", "answerable"), ("found", "targets"))]
        return (*recall, sum(m["extra"] for m in groups), sum(m["noise_rows"] for m in groups),
                -item["params"]["floor"], item["params"]["weak_limit"])

    return min(feasible, key=order)["params"], results


def sources():
    names = [Path(__file__), HERE / "replay.py", Path(POLICY.__file__), Path(POLICY.rule.__file__),
             Path(fx.__file__), ROOT / "training/evaluate_20261218.py", ROOT / "benchmarks/locomo_local.py",
             ROOT / "benchmarks/lme_cases.py", ROOT / "src/agents_memory_ledger/engine/holographic/retrieval.py",
             ROOT / "src/agents_memory_ledger/engine/semantic/__init__.py",
             sc.OUT / "keyword-audit/public.py", sc.OUT / "keyword-audit/paired.py",
             ROOT / "src/agents_memory_ledger/engine/holographic/screen.py"]
    current = {path.relative_to(ROOT).as_posix(): file_sha(path) for path in names}
    if LOCK.exists():
        frozen = load(LOCK)["sources"]
        require(profile_replay.current_files(frozen) == current, "challenge source drift")
        return frozen
    return current


def develop():
    require(file_sha(sc.LOCK) == PARENT, "parent drift")
    spec = load(sc.LOCK)
    require(spec["policy_sha256"] == file_sha(Path(POLICY.__file__)) and
            profile_replay.matches(POLICY.rule.__file__, spec["decision_sha256"]), "rule drift")
    path = sc.DEV / (PROFILE + ".json")
    require(file_sha(path) == spec["profiles"][PROFILE]["input_sha256"][PROFILE], "scores drift")
    raw = load(path)
    require(raw["inputs"] == POLICY.DEV_HASH and raw["profile"] == PROFILE and
            raw["model"] == spec["models"][PROFILE]["model"] and
            spec["models"][PROFILE]["cuts"]["primary"] == .50, "profile mismatch")
    data = {}
    for g, rows in POLICY.dev_rows().items():
        require(not any(r.get("ok") for r in rows), "unhandled optional targets")
        data[g] = [(POLICY.fold(g, r["key"]), dev_inputs(r, raw["scores"][g][r["key"]]), set(r["targets"]))
                   for r in rows]
    params, curve = choose(data)
    folds, cv = [], {g: Counter() for g in data}
    for i in range(5):
        val, _ = choose({g: [r for r in rows if r[0] != i] for g, rows in data.items()})
        folds.append(val)
        for g, rows in data.items():
            cv[g].update(measure([r for r in rows if r[0] == i], val))
    return dict(parent=PARENT, profile=PROFILE, adapter=raw["model"]["sha256"], dev_scores=file_sha(path),
                original={g: measure(rows, None) for g, rows in data.items()}, params=params, curve=curve,
                grouped_cv=dict(params=folds, scores=cv), goals=GOALS, sources=sources())


if __name__ == "__main__":
    record = develop()
    if LOCK.exists():
        original = load(LOCK)
        original.pop("utc")
        require(record == original, "development drift")
    else:
        save(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), **record))
    print("FROZEN", file_sha(LOCK), record["params"], record["original"])
    print("CHALLENGER", next(r for r in record["curve"] if r["params"] == record["params"]))
    print("GROUPED", record["grouped_cv"])
