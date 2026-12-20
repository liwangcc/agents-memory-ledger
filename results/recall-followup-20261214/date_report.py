"""Validate saved paired HTTP receipts and reuse only exact reader prompts. No API calls."""
from collections import Counter, defaultdict
from pathlib import Path
import csv, hashlib, json, math, statistics, sys

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path[:0] = [str(root / "src"), str(root / "benchmarks")]
from calendar_rule import MONTHS, NAMES, matches, parse, rule
from full_report import benchmark_f1
from locomo_local import prepare
from locomo_reader import score
from shared_reader import MODEL, source, key

ARMS = ("base", "narrow", "wide")
LOCK = "fea4a58185986372aca73bb822c047661dfa71241f2c0b1b823bb600059ca929"
labels_sha = "b9b1aae0ed418b032e0bfa54072333b78d84c35884e64529f4e027c302fab4a2"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def timing(arr):
    return dict(n=len(arr), p50_ms=round(statistics.median(arr), 3),
                p95_ms=sorted(arr)[math.ceil(.95*len(arr))-1])
def caches():
    folder = root / "results/full-local"
    by_key = {}
    files = {}
    for p in [*sorted(folder.glob("locomo-[0-9]-*.json")), folder / "pointer-first.json"]:
        v = read(p)
        assert v["model"] == MODEL
        files[p.name] = sha(p)
        for r in v["rows"]:
            assert (r["answer"].strip().upper().rstrip(".!") == "UNKNOWN") == r["abstain"]
            if r["finish"] == "stop":
                item = (r["answer"], r["abstain"])
                assert by_key.setdefault(r["key"], item) == item, p
    return by_key, files

def check(i, fixture):
    receipt = read(here / f"paired/{i}.json")
    assert receipt["index"] == i and receipt["lock"] == LOCK
    assert len({r["qid"] for r in receipt["rows"]}) == len(receipt["rows"])
    facts = {f["id"]: f["content"] for f in fixture["facts"]}
    push = 0
    for q, row in zip(fixture["queries"], receipt["rows"], strict=True):
        assert row["qid"] == q["id"]
        date = parse(q["text"])
        assert row["eligible"] == bool(date)
        arms = row["arms"]
        assert set(arms) == (set(ARMS) if date or i == 10 else {"base"})
        b = arms["base"]
        assert b["first"] == b["orig"]
        assert bool(row["push"]) == (i == 10 or bool(date and not push))
        if row["push"]:
            assert set(row["push"]) == {"person", "unverified"}
            assert all(v["consistent"] is True for v in row["push"].values())
            push += 1
        for name, r in arms.items():
            assert name == r["arm"] and r["ms"] > 0
            assert all(r[k] == b[k] for k in ("orig", "ptr", "read", "stage"))
            assert r["shown"] == r["first"] + r["extra"]
            assert len(r["shown"]) == len(set(r["shown"])) and set(r["shown"]) <= facts.keys()
            assert not r["extra"] or r["hop"]
            if r["first"] == b["first"]:
                assert all(r[k] == b[k] for k in ("shown", "pointers", "hop"))
            else:
                assert date and name != "base"
        n = arms.get("narrow", b)
        prob = None
        if n["first"] != b["first"]:
            assert n["eligible"] and not b["shown"] and n["first"] == b["ptr"][:1] == b["pointers"][:1]
            fid, = n["first"]
            (fid, strict, rank, cos, words), = [x for x in b["read"] if x[0] == fid]
            prob = rule.probability(strict, words, rank == 0)
            assert prob >= rule.ADD and strict >= rule.POINTER_STRICT and cos >= rule.POINTER_COS
            assert matches(facts[fid], date)
            removed = Counter(NAMES(q["text"])) - Counter(NAMES(date[0]))
            assert sum(removed.values()) == 1 and next(iter(removed)).lower() in MONTHS
        yield q, row, facts, prob

def answer(q, qa, facts, ids, cache):
    notes = "\n".join(facts[f] for f in ids)
    ident = key(f"Notes:\n{notes}\nQuestion: {q['text']}")
    if ident not in cache:
        return ident, None, None, None
    text, unknown = cache[ident]
    if q["category"] == 5:
        return ident, int(unknown), None, None
    a = qa["answer"]
    return ident, int(unknown), score(text, a), benchmark_f1(text, str(a), q["category"])

def reader_delta(c, orig, new, adv):
    if orig[0] == new[0]:
        return
    typ = "adv" if adv else "answer"
    c[typ+"_changed"] += 1
    ok = orig[1] is not None and new[1] is not None
    c[typ+"_paired"] += int(ok)
    for measure, k in (("abstain", 1), ("f1", 2), ("benchmark_f1", 3)):
        if adv and k > 1:
            continue
        x, y = orig[k], new[k]
        field = typ+"_"+measure
        c[field+"_min"] += (0 if y is None else y) - (1 if x is None else x)
        c[field+"_max"] += (1 if y is None else y) - (0 if x is None else x)
        if ok:
            c[field+"_delta"] += y-x
            c[field+"_up"] += int(y > x)
            c[field+"_down"] += int(y < x)

def main(dataset, out=here):
    lock = read(here / "date-lock.json")
    assert sha(here / "date-lock.json") == LOCK
    assert all(sha(here / k) == v for k,v in lock["files"].items())
    assert sha(here / "package.json") == lock["host"]["package"]
    assert sha(here / "control-labels.json") == labels_sha
    raw = source(dataset)
    fixtures = list(map(prepare, raw))
    public = [dict(f, queries=[dict(id=q["id"], text=q["text"]) for q in f["queries"]]) for f in fixtures]
    assert hashlib.sha256(json.dumps(public,ensure_ascii=False).encode()).hexdigest() == read(here / "package.json")["files"]["samples.json"]
    cache, files = caches()
    results = {a: Counter() for a in ARMS}
    segments, cats, reader = (defaultdict(Counter) for _ in range(3))
    times = defaultdict(list)
    controls, detail, alignment = [], [], Counter()
    ctrl = {a: Counter() for a in ARMS}
    labels = read(here / "control-labels.json")
    for q, row, facts, prob in check(10, read(here / "controls.json")):
        ev = set(labels.pop(q["id"]))
        x = dict(qid=q["id"], eligible=row["eligible"], gold=" ".join(sorted(ev)))
        for arm, r in row["arms"].items():
            shown = set(r["shown"][:5])
            x[arm] = " ".join(r["shown"][:5])
            ctrl[arm].update(positive=int(bool(ev)), hit=int(bool(ev & shown)), negative=int(not ev),
                             nonempty_negative=int(not ev and shown != set()), exact=int(shown == ev),
                             unmarked=len(shown-ev), changes=int(r["shown"] != row["arms"]["base"]["shown"]))
        controls.append(x)
    assert not labels and len(controls) == 24
    for i, fixture in enumerate(fixtures):
        old_file = root / f"results/locomo-dated-{i}-ledger.json"
        files[old_file.name] = sha(old_file)
        for (q, row, facts, prob), old in zip(check(i, fixture), read(old_file)["rows"], strict=True):
            j, cat, ev = q["id"], q["category"], set(q["gold"])
            assert (old["qid"], old["category"], set(old["gold"])) == (j, cat, ev)
            adv = cat == 5
            valid = not adv and bool(ev)
            qa = raw[i]["qa"][int(j)]
            b = row["arms"]["base"]
            init = b["shown"][:5]
            alignment.update(total=1, eligible=int(row["eligible"]), push_queries=int(bool(row["push"])),
                             old_order=int(old["shown"] == init), old_set=int(set(old["shown"]) == set(init)),
                             old_hit=int(valid and bool(ev.intersection(old["shown"]))),
                             base_judge_ran=int(b["stage"] == "ran"))
            listed = dict(index=i, qid=j, category=cat, gold=" ".join(sorted(ev)), eligible=row["eligible"],
                          push=bool(row["push"]), old=" ".join(old["shown"]), first_pointer=" ".join(b["ptr"][:1]),
                          narrow_p=prob, stage=b["stage"])
            memo = {}
            for a in ARMS:
                r = row["arms"].get(a, b)
                shown = r["shown"][:5]
                ids = set(shown)
                before, now = bool(ev.intersection(init)), bool(ev & ids)
                changed = shown != init
                if row["eligible"]:
                    times[a].append(r["ms"])
                    times[a+"_paired_delta"].append(round(r["ms"]-b["ms"],3))
                stats = Counter(total=1, eligible=int(row["eligible"]), changed=int(changed),
                                changed_first=int(r["first"] != b["first"]),
                                hop_attempt=int(r["hop"]), hop_added=int(bool(r["extra"])),
                                hop_items=len(r["extra"]), changed_with_hop=int(changed and bool(r["extra"])),
                                changed_hop_items=len(r["extra"]) if changed else 0,
                                tail=max(0,len(r["shown"])-5))
                if valid:
                    stats.update(valid=1, empty=int(not ids), hit=int(now), complete=int(ev <= ids),
                                 new_hit=int(now and not before), lost_hit=int(before and not now),
                                 changed_valid=int(changed), matched=len(ev & ids), count=len(ids),
                                 new_evidence=len((ids-set(init)) & ev), lost_evidence=len((set(init)-ids) & ev),
                                 added_unmarked=len(ids-set(init)-ev), removed_unmarked=len(set(init)-ids-ev),
                                 first_hit=int(bool(ev.intersection(r["first"][:5]))),
                                 new_hit_via_hop=int(now and not before and not ev.intersection(r["first"][:5])))
                elif adv:
                    stats.update(adv=1, adv_nonempty=int(bool(ids)), adv_changed=int(changed), adv_items=len(ids),
                                 adv_new=int(bool(ids) and not init), adv_removed=int(not ids and bool(init)))
                else:
                    stats.update(no_label=1, no_label_changed=int(changed), no_label_nonempty=int(bool(ids)))
                if tuple(shown) not in memo:
                    memo[tuple(shown)] = answer(q, qa, facts, shown, cache)
                ans = memo[tuple(shown)]
                if ans[1] is not None:
                    if adv:
                        stats.update(adv_cache=1, adv_refused=ans[1])
                    else:
                        stats.update(answer_cache=1, answer_refused=ans[1], sum_f1=ans[2], sum_benchmark_f1=ans[3])
                results[a].update(stats)
                segments[f"{i}/{a}"].update(stats)
                cats[f"{cat}/{a}"].update(stats)
                reader_delta(reader[a], memo[tuple(init)], ans, adv)
                for k, v in dict(shown=" ".join(shown), extra=" ".join(r["extra"]), hit=int(now) if valid else None,
                                 changed=changed, ms=r["ms"] if row["eligible"] else None,
                                 key=ans[0], unknown=ans[1], f1=ans[2], benchmark_f1=ans[3]).items():
                    listed[a+"_"+k] = v
            detail.append(listed)
    assert (alignment["total"], alignment["eligible"], alignment["old_hit"]) == (1986,240,1168)
    for a, c in results.items():
        assert (c["valid"], c["no_label"], c["adv"]) == (1527,13,446)
        assert c["hit"] == results["base"]["hit"] + c["new_hit"] - c["lost_hit"]
        c["precision_pct"] = 100*c["matched"]/c["count"]
        for k in ["f1", "benchmark_f1"]:
            lo = c["sum_"+k]
            c[k+"_pct_bounds"] = [100*lo/1540, 100*(lo+1540-c["answer_cache"])/1540]
            reader[a][k+"_delta_pct_bounds"] = [100*reader[a]["answer_"+k+"_"+x]/1540 for x in ["min","max"]]
        assert c["changed"] == reader[a]["answer_changed"] + reader[a]["adv_changed"]
    report = dict(sha=LOCK, model=MODEL, alignment=alignment, totals=results, by_segment=segments, by_category=cats,
                  paired_reader=reader, latency={k:timing(v) for k,v in times.items()}, synthetic=ctrl,
                  source_files=files)
    write_csv(out / "controls.csv", controls)
    write_csv(out / "date-rows.csv", detail)
    (out / "date-report.json").write_bytes((json.dumps(report, ensure_ascii=False, indent=2)+"\n").encode())
    return report

if __name__ == "__main__":
    r = main(sys.argv[1])
    for k in ["alignment","totals","latency","synthetic","paired_reader"]:
        print(k, json.dumps(r[k]))
