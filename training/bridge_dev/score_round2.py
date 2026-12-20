"""Recompute paired metrics from synthetic round-two receipts only (standard library)."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from report import digest, stats
from stories import build, STORIES


def truncate(row, sizes, mode):
    if mode == "full":
        return row
    final = row["final"]
    if mode == "native_only":
        chosen = final[:len(row["native"])]
    elif mode == "require_native":
        chosen = final if row["native"] else []
    elif mode == "prefix_3":
        chosen = final[:3]
    else:
        raise ValueError(mode)
    return dict(row, final=chosen, tokens=sum(sizes[k] for k in chosen))


def details(pairs):
    totals = stats(pairs)
    extra = Counter()
    for q, r, a in pairs:
        if not q["refs"]:
            extra["empty_bodies"] += len(r["final"])
            continue
        gold = set(q["refs"])
        key = q["refs"][-1]
        selected, original = set(r["final"]), set(a["final"])
        initial = set(r["first"])
        original_pool = initial | set(r["second"]) | set(r["lexical"])
        pool = original_pool | set(r["semantic"])
        extra.update(leaf=int(key in selected), leaf_first=int(key in initial),
                     leaf_pool=int(key in pool), complete_pool=int(gold <= pool),
                     leaf_semantic_new=int(key in pool-original_pool),
                     leaf_gain=int(key in selected-original), leaf_loss=int(key in original-selected),
                     full_gain=int(gold <= selected and not gold <= original),
                     full_loss=int(gold <= original and not gold <= selected),
                     partial=int(bool(gold & selected) and key not in selected))
    return dict(totals, **extra)


def compute(directory):
    directory = Path(directory)
    plan = json.loads((directory/"plan.json").read_bytes())
    assert set(plan["arms"]) == set("ABTCDV") and plan["cap"] == 128
    stores = [build(n) for n in range(len(STORIES))]
    assert plan["stores"] == digest(json.dumps(stores, ensure_ascii=False, sort_keys=True,
                                                separators=(",", ":")).encode())
    for script, expected in plan["scripts"].items():
        assert digest(Path(__file__).with_name(script).read_bytes()) == expected
    files, data = {}, {}
    for n, (texts, queries) in enumerate(stores):
        for arm in plan["arms"]:
            filename = f"{n}-{arm}.json"
            raw = (directory/filename).read_bytes()
            files[filename] = digest(raw)
            bank = data[n, arm] = json.loads(raw)
            assert len(bank["rows"]) == len(queries)
            assert set(bank["sizes"]) == set(texts) and bank["sizes"] == data[n, "A"]["sizes"]
            for row in bank["rows"]:
                for stage in ("first", "native", "second", "lexical", "semantic", "eligible", "added", "final"):
                    assert set(row[stage]) <= set(texts) and len(row[stage]) == len(set(row[stage]))
                assert len(row["final"]) <= 5
                assert row["tokens"] == sum(bank["sizes"][k] for k in row["final"]) <= plan["cap"]
                assert set(row["added"]) <= set(row["semantic"]) and len(row["semantic"]) <= 8
                assert not row["semantic"] or arm in "CD"
                assert row["final"][:len(row["native"])] == row["native"][:len(row["final"])]
                assert set(row["final"]) <= set(row["native"] + row["eligible"] + row["added"])
    result = {}
    for arm in plan["arms"]:
        base = {"T": "B", "D": "T"}.get(arm, "A")
        modes, groups, per_store = defaultdict(list), defaultdict(list), defaultdict(list)
        vs_parent = []
        for n, (_, qs) in enumerate(stores):
            bank = data[n, arm]
            for j, q in enumerate(qs):
                r = bank["rows"][j]
                a = data[n, "A"]["rows"][j]
                parent = data[n, base]["rows"][j]
                vs_parent.append((q, r, parent))
                for mode in plan["diagnostics"]:
                    out = truncate(r, bank["sizes"], mode)
                    modes[mode].append((q, out, a))
                groups[q["kind"]].append((q, r, a))
                if q["kind"] == "bridge":
                    groups["bridge_" + str(len(q["refs"]))].append((q, r, a))
                per_store[str(n)].append((q, r, a))
        result[arm] = dict(
            modes={k: details(v) for k, v in modes.items()},
            by_kind={k: details(v) for k, v in groups.items()},
            by_store={k: details(v) for k, v in per_store.items()},
            parent=base, vs_parent=details(vs_parent),
            prefix_changes=sum(r["native"] != ref["native"] for _, r, ref in vs_parent),
            write_ms=round(sum(data[n, arm]["write_ms"] for n in range(len(stores))), 2),
            peak_mib=max(data[n, arm]["peak_mib"] for n in range(len(stores))))
    return dict(plan=digest((directory/"plan.json").read_bytes()), receipts=files, summary=result)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    res = compute(out)
    target = out/"summary.json"
    if target.exists():
        assert json.loads(target.read_bytes()) == res
    else:
        with target.open("x", encoding="utf8") as stream:
            json.dump(res, stream, indent=2)
    for arm, rec in res["summary"].items():
        print(arm, rec["modes"]["full"], rec["peak_mib"])
    print("CHECKED", len(res["receipts"]))
