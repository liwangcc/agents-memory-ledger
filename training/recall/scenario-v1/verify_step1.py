"""Read-only preflight for the proposed scenario-v1 recipe. No training or model loading."""
import ast
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, groupby
from pathlib import Path
import json
import math
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "training/runs/judge-q3r-0.6b-20261214-2"
BENCH = ROOT / "benchmarks"
CACHE = BENCH / "results/task-v2"
SEM = ROOT / "src/agents_memory_ledger/engine/semantic"
sys.path[:0] = [str(BENCH), str(SEM)]
import task_gate as gate
import task_recall as v2
import judged_recall as rule
from agents_memory_ledger.titles import Titles

INPUTS = {}


def raw(path):
    data = path.read_bytes()
    key = (path.relative_to(ROOT) if path.is_relative_to(ROOT) else
           Path("recall-race") / path.relative_to(v2.RACE))
    INPUTS[key.as_posix()] = sha256(data).hexdigest()
    return data


def read(path):
    return json.loads(raw(path))


def formatter():
    # Use the production pure functions without importing or starting a model service.
    scope = {}
    for path in (SEM.parent / "holographic/text.py", SEM / "managed_server.py"):
        tree = ast.parse(raw(path))
        tree.body = [node for node in tree.body
                     if (isinstance(node, ast.FunctionDef) and node.name in {"_keywords", "_join_tags", "judge_doc"})
                     or (isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in {
                         "_KW", "_KW_MARK", "(_MAX_KEYWORDS, _MAX_KEYWORD_CHARS)"})]
        exec(compile(tree, str(path), "exec"), scope)

    def doc(text, kw):
        return scope["judge_doc"](text, scope["_join_tags"]("", scope["_keywords"](kw)))

    assert doc("body", []) == "body"
    return doc


def validate_archives():
    manifest = read(RUN / "manifest.json")
    # This preflight describes the December 14 run, whose trainer and labels predate the relabel.
    package = CACHE / "ledger-3080-history-20261214.zip"
    assert sha256(raw(package)).hexdigest() == "98c07795065fa072fd07e78e654e12484ef24505d9bd31eaebf2aa72d34140c5"
    with zipfile.ZipFile(package) as archive:
        assert manifest["script_sha256"] == sha256(archive.read("training/train.py")).hexdigest()
        original = archive.read("training/recall/task-v2/reviewed/rows.jsonl")
    assert manifest["adapter_sha256"] == sha256(raw(RUN / "adapter_model.safetensors")).hexdigest()
    assert gate.LEGACY_SHA == sha256(raw(gate.OLD / "adapter.safetensors")).hexdigest()
    for filename in ("task_gate.py", "run.py", "judge.py", "judge-task-candidates.json"):
        raw(BENCH / filename)
    for filename in ("v4_data.py", "task_recall.py", "history_review.py"):
        raw(ROOT / "training" / filename)
    for filename in ("managed_server.py", "judged_recall.py"):
        raw(SEM / filename)
    raw(SEM.parent / "holographic/text.py")
    for name in ("core.py", "titles.py", "toolface.py"):
        raw(ROOT / "src/agents_memory_ledger" / name)
    raw(ROOT / "docs/TRAINING.md")
    raw(HERE.parent / "labeling-standard-20261214.md")
    raw(HERE.parent / "supplement-spec-20261213.md")
    for filename in ("review.json", "exclude.json", "launch.py", "README.md"):
        raw(v2.HERE / filename)
    for filename in ("audit.json", "codex.jsonl", "qwen.jsonl", "rows.jsonl"):
        raw(v2.REVIEWED / filename)
    data = manifest["data"]
    current, audit = v2.sealed(v2.REVIEWED)
    assert sha256(original).hexdigest() == data["files"][-1]["sha256"] == audit["generic_relabel"]["source_sha256"]
    assert v2.lines({k: v for k, v in r.items() if k != "no_label"} for r in current) == original
    rows = list(map(json.loads, original.splitlines()))
    plan = read(v2.HERE / "history-20261214.json")
    assert plan["changes"] == data["history_review"]["changes"]
    changes = plan["changes"].copy()
    excluded = set(data["exclusions"]["pair_ids"])
    assert excluded == {f"lib_05/18/a{i}" for i in range(1, 25)}
    counts = defaultdict(Counter)
    widths = Counter()
    doc = formatter()

    def record(group, y, kw):
        counts[group].update(pairs=1, positives=int(y), with_keywords=int(bool(kw)))

    for i, info in enumerate(data["files"][:-1], 1):
        path = v2.RACE / f"finetune/data/lib_{i:02}.json"
        buf = raw(path)
        assert sha256(buf).hexdigest() == info["sha256"]
        lib = json.loads(buf)
        widths.update(len(kw) for _, _, kw in lib["facts"])
        for _, text, kw in lib["facts"]:
            assert doc(text, kw) == text + "\nKeywords: " + ", ".join(kw)
        for j, (_, _, wanted) in enumerate(lib["msgs"]):
            for fid, _, kw in lib["facts"]:
                key = f"{path.stem}/{j}/{fid}"
                if key in excluded:
                    continue
                y = fid in wanted
                if change := changes.pop(key, None):
                    assert y == (change["original"] == "YES")
                    if change["action"] == "DROP":
                        continue
                    y = change["action"] == "YES"
                record("old_" + info["split"], y, kw)
    assert not changes and i == 30
    for row in rows:
        assert "\nKeywords:" not in row["fact"] and "keywords" not in row
        for field in v2.LABELS:
            record("v2_" + row["split"], v2.target(row, field), False)
    for group in counts.values():
        group["prior_logit"] = math.log(group["positives"] / (group["pairs"] - group["positives"]))
    dev = [r for r in rows if r["split"] == "dev"]
    return manifest, dict(counts=counts, old_fact_keyword_lengths=dict(widths),
                          historical_documents_matched=sum(widths.values()), empty_keywords_append_line=False,
                          dev_shared_queries=len({r["yes"] for r in dev} & {r["no"] for r in dev}))


def fixtures(rows):
    stores = read(v2.RACE / "pack/stores.json")
    probe = read(v2.RACE / "round2/task_probe.json")
    mapping = {"|".join(q[x] for x in ("set", "lang", "qid")): name
               for name, store in stores.items() for q in store["queries"]}
    kw = {name: {f["key"]: f["keywords"] for f in store["facts"]} for name, store in stores.items()}
    counts = defaultdict(Counter)
    doc = formatter()
    for row in rows:
        name = probe["store"] if row["group"] == "tasks" else mapping[row["key"]]
        for d in row["docs"]:
            counts[row["group"]].update(pairs=1, with_keywords=int(bool(kw[name][d["key"]])))
    for name in ("synthetic-semantic", "synthetic-two-hop", "task-recall-dev"):
        fixture = read(BENCH / (name + ".json"))
        if name == "task-recall-dev":
            counts[name]["without_space"] = sum(" " not in x["fact"] for x in fixture)
            counts[name]["over_40_first_token"] = sum(len(x["fact"].split()[0]) > 40 for x in fixture)
            fixture = gate.task_fixture(fixture)
        facts = fixture["facts"]
        counts[name].update(facts=len(facts), queries=len(fixture["queries"]))
        for f in facts:
            title = f.get("title") or f["id"]
            # The new fact path needs no store lookups. Verify the real title injection.
            titles = Titles(None, type("Engine", (), {"split_tags": None}), lambda _: None, None)
            args = dict(action="add", title=title, keywords=f["keywords"])
            assert titles.problem("fact_store", args) is None
            keywords = titles.known(args)["keywords"]
            assert keywords[0] == title
            counts[name].update(with_keywords=int(doc(f["content"], keywords) != f["content"]),
                                id_as_title=int(not f.get("title")))
    return counts


def run_decide(rows, scores, arm, a=1., b=0.):
    receipts = {}
    c = Counter()
    for r in rows:
        k = r["key"]
        docs = r["docs"]
        facts = [dict(fact_id=d["key"], rank=d["rank"], cos=d["cos"],
                      strict=a * (d["A"] if arm == "live" else scores[k][d["key"]]) + b) for d in docs]
        words = {d["key"] for d in docs if d["words"]}
        addable = {d["key"] for d in docs if d["addable"]}
        full, ptr = rule.decide(facts, r["base"], words, r["ask"], .55, 7, addable.__contains__)
        receipts[k] = dict(full=full, pointers=ptr)
        t = set(r["targets"])
        c.update(hit5=int(bool(t.intersection(full[:5]))), wrong_full=len(set(full) - t),
                 multi=int(len(t) > 1 and t.issubset(full[:5])), exact=int(set(full) == t))
    return receipts, dict(c)


def affine(rows, scores, old, new):
    # Each eligible document crosses KEEP at a common threshold on m*a+c.
    # With a positive slope, only intersections of different lines can change their order.
    assert (rule.KEEP, rule.ADD, rule._STRICT, rule._WORDS, rule._CLOSEST) == (.2, .2, .5502, .5578, 2.3547)
    lines = defaultdict(list)
    targets, quiet = {}, {}
    for r in rows:
        k = r["key"]
        targets[k] = set(r["targets"])
        quiet[k] = [not targets[k] and not any(rec[k].values()) for rec in (old, new)]
        for i, d in enumerate(r["docs"]):
            if d["key"] not in r["base"] and not (r["ask"] and d["addable"]):
                continue
            s = scores[k][d["key"]]
            assert (8 * s).is_integer()
            m, c = 5502 * int(8 * s), 8 * (5578 * d["words"] + 23547 * (d["rank"] == 0))
            lines[m, c].append((k, i, d["key"] in targets[k]))
    losses = {k for k, t in targets.items() if t.intersection(old[k]["full"][:5])
              and not t.intersection(new[k]["full"][:5])}
    blocked = {}
    for (m, c), candidates in lines.items():
        for k, _, y in candidates:
            if y and k in losses:
                blocked.setdefault(k, []).append([
                    len({j for (u, v), items in lines.items() if v == c and u > m
                         for j, _, _ in items if quiet[j][arm]}) for arm in (0, 1)])
    crossings = sorted({Fraction(d-c, m-n) for (m, c), (n, d) in combinations(lines, 2) if (d-c)*(m-n) > 0})
    mids = [(l+r)/2 for l, r in zip([Fraction(0)] + crossings, crossings + [crossings[-1]+2])]
    frontier = {}
    max_full = 0
    for a in mids + crossings:
        def logit(line):
            m, c = line
            return m*a.numerator + c*a.denominator

        shown, positives = Counter(), Counter()
        hit = wrong = multi = 0
        previous = None
        for value, tied in groupby(sorted(lines, key=logit, reverse=True), logit):
            if previous is not None:
                # Between consecutive scores the accepted set is constant. Never split ties.
                if (hit, multi, wrong) not in frontier:
                    midpoint = (previous + value) / (2 * 80000 * a.denominator)
                    b = (math.log(rule.KEEP/(1-rule.KEEP)) - rule._BIAS - midpoint) / rule._STRICT
                    frontier[hit, multi, wrong] = (float(a), b)
            for k, _, y in sorted(item for line in tied for item in lines[line]):
                if shown[k] >= 7:
                    continue
                shown[k] += 1
                wrong += not y
                if y and shown[k] <= 5:
                    positives[k] += 1
                    hit += positives[k] == 1
                    multi += len(targets[k]) > 1 and positives[k] == len(targets[k])
            if wrong > 25:
                break
            max_full = max(max_full, max(shown.values()))
            previous = value
        else:
            raise ValueError("expected to exhaust budget before accepting all candidates")
    high = max(h for h, _, _ in frontier)
    best = []
    for (h, m, w), (a, b) in sorted(frontier.items()):
        if h != high:
            continue
        _, check = run_decide(rows, scores, "A", a, b)
        assert (h, m, w) == (check["hit5"], check["multi"], check["wrong_full"])
        best.append(dict(hit5=h, multi=m, wrong_full=w, replay_witness_only=dict(a=a, b=b)))
    return dict(positive_crossings=len(crossings), intervals=len(mids), unique_lines=len(lines),
                max_full_within_budget=max_full, best_outcomes=best, lost=len(losses),
                with_higher_quiet_distractor_by_reference={
                    name: sum(any(pair[i] for pair in items) for items in blocked.values())
                    for i, name in enumerate(("live", "A"))},
                same_bucket_counts_live_then_A=blocked)


def legacy_checks(rows, records):
    demo = [dict(key="r", targets=["a", "b"], ok=[], docs=[dict(key=x) for x in "ab"])]
    before = {"r": dict(full=["a"], pointers=[])}
    after = {"r": dict(full=["b", "a"], pointers=[])}
    fixture = dict(facts=[dict(id=x) for x in "ab"], queries=[dict(id="r", targets=["a", "b"])])
    service = [dict(rows=[dict(qid="r", shown=r["r"]["full"], pointers=[], tail=[])]) for r in (before, after)]
    held = [r for r in rows if r["group"] != "dev"]
    same_top5 = Counter()
    for r in held:
        a, b = [s[r["key"]]["full"] for s in records]
        for i, fid in enumerate(a[:5]):
            if fid in r["targets"] and fid in b[:5] and fid not in b[:i+1]:
                same_top5["target_rank_drops"] += 1
                correct = set(b[:b.index(fid)]).intersection(r["targets"]) - set(a[:i])
                same_top5["correct_moved_ahead"] += int(bool(correct))
                same_top5["newly_added_correct_ahead"] += int(bool(correct - set(a[:5])))
    return dict(history_fixture=gate.history_problems(demo, before, after),
                service_fixture=gate.run.regressions(*service, fixture), observed_held=same_top5)


def main():
    if not __debug__:
        raise ValueError("checks require assertions")
    manifest, train = validate_archives()
    cache = read(CACHE / "history-analysis-20261213/scores.json")
    dev = read(CACHE / "history-review-20261214/dev_scores.json")
    hist = read(RUN / "results/gate-history-1797229103809908652.json")
    service = read(RUN / "results/gate-service-1797229653411337700.json")
    from profile_replay import matches
    assert matches(SEM / "judged_recall.py", cache["rule"])
    assert dev["adapter"] == manifest["adapter_sha256"] == hist["candidate_sha256"] == service["candidate_sha256"]
    assert cache["A"] == gate.LEGACY_SHA == hist["baseline_sha256"] == service["baseline_sha256"]
    assert dev["dev_sha"] == manifest["data"]["encoded_rows_sha256"]["dev"]
    all_rows = cache["rows"]
    rows = [r for r in all_rows if r["group"] == "dev"]
    assert len(rows) == 258 and set(dev["jdev"]) == {r["key"] for r in rows}
    assert all(not r["ok"] for r in rows)
    receipts, baseline = [], {}
    for i, arm in enumerate(("live", "A")):
        rec, baseline[arm] = run_decide(rows, dev["jdev"], arm)
        assert all(v == hist["records"][i][k] for k, v in rec.items())
        receipts.append(rec)
    old = [r for r in dev["internal"] if r["id"].startswith("lib_")]
    assert len(old) == 2592
    loss = math.fsum(math.log1p(math.exp((1-2*r["y"])*r["value"])) for r in old)/len(old)
    return dict(training=train, evaluation=fixtures(all_rows), original=baseline,
                A_old_dev_loss_4060=loss, affine=affine(rows, dev["jdev"], *receipts),
                legacy=legacy_checks(all_rows, hist["records"]), baseline_seed=manifest["seed"],
                audit_randomness=None, sha256=INPUTS)


if __name__ == "__main__":
    result = json.dumps(main(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if len(sys.argv) == 1:
        print(result, end="")
    else:
        with Path(sys.argv[1]).open("x", encoding="utf-8", newline="\n") as dest:
            dest.write(result)
