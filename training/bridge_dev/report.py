"""Score completed synthetic receipts offline, without models."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

from cases import build, SCENES


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stats(rows):
    c = Counter()
    for q, out, baseline in rows:
        refs, final = set(q["refs"]), out["final"]
        hit = refs.intersection(final)
        old = refs.intersection(baseline["final"])
        pool = set(out["first"] + out["lexical"] + out["second"] + out["semantic"])
        usable = set(out["eligible"] + out["native"] + out["semantic"])
        assert set(final) <= usable <= pool
        c.update(n=1, positive=int(bool(refs)), targets=len(refs), hit=int(bool(hit)), found=len(hit),
                 full=int(bool(refs) and hit == refs), extra=len(final)-len(hit), tokens=out["tokens"],
                 empty=int(not refs), fp=int(not refs and bool(final)), empty_tokens=out["tokens"] if not refs else 0,
                 new_fp=int(not refs and bool(final) and not baseline["final"]),
                 fixed_fp=int(not refs and not final and bool(baseline["final"])),
                 gained=int(bool(hit) and not old), lost=int(not hit and bool(old)),
                 first=int(bool(refs.intersection(out["first"]))), reachable=int(bool(refs & pool)),
                 usable=int(bool(refs & usable)), clipped=int(out["truncated"]),
                 semantic_calls=int(bool(out["semantic"])), semantic_pairs=len(out["semantic"]),
                 semantic_shown=len(set(final) & set(out["added"])),
                 added_evidence=len(hit.intersection(out["added"])),
                 paired_changes=int(final != baseline["final"]))
        if q["kind"] == "update":
            before, latest = q["refs"]
            c.update(latest=int(latest in hit), stale_only=int(before in hit and latest not in hit),
                     old_first=int(hit == refs and final.index(before) < final.index(latest)))
    times = sorted(out["ms"] for _, out, _ in rows)
    return dict(c, p50=times[math.ceil(.50*len(times))-1], p95=times[math.ceil(.95*len(times))-1])


def report(path):
    plan = json.loads((path/"plan.json").read_bytes())
    stores = [build(scene) for scene in SCENES]
    assert plan["stores"] == digest(json.dumps(stores, ensure_ascii=False, sort_keys=True,
                                                separators=(",", ":")).encode())
    for script, expected in plan["scripts"].items():
        assert digest(Path(__file__).with_name(script).read_bytes()) == expected
    assert set(plan["arms"]) == set("ABCDV")
    data, hashes = {}, {}
    for n, (texts, queries) in enumerate(stores):
        for arm in plan["arms"]:
            filename = f"{n}-{arm}.json"
            raw = (path/filename).read_bytes()
            hashes[filename] = digest(raw)
            bank = data[n, arm] = json.loads(raw)
            assert len(bank["rows"]) == len(queries)
            assert set(bank["sizes"]) == set(texts)
            assert bank["sizes"] == data[n, "A"]["sizes"]
            for row in bank["rows"]:
                keys = row["final"]
                assert len(set(keys)) == len(keys) <= 5
                assert row["tokens"] == sum(bank["sizes"][k] for k in keys) <= plan["cap"]
                assert set(row["added"]) <= set(row["semantic"]) and len(row["semantic"]) <= 8
                assert not row["semantic"] or arm in "CD"
                assert keys[:min(len(keys), len(row["native"]))] == row["native"][:len(keys)]
    summary = {}
    for arm in plan["arms"]:
        rows, groups = [], defaultdict(list)
        for n, (_, queries) in enumerate(stores):
            for i, q in enumerate(queries):
                row = data[n, arm]["rows"][i]
                ref = data[n, "A"]["rows"][i]
                rows.append((q, row, ref))
                groups[q["kind"]].append(rows[-1])
        summary[arm] = dict(total=stats(rows), by_kind={k: stats(v) for k, v in groups.items()},
                            peak_mib=max(data[n, arm]["peak_mib"] for n in range(len(stores))),
                            write_ms=round(sum(data[n, arm]["write_ms"] for n in range(len(stores))), 2))
    for a, b in [("A","C"), ("B","D")]:
        pairs = [(q, rb, ra) for n, (_, queries) in enumerate(stores)
                 for q, ra, rb in zip(queries, data[n,a]["rows"], data[n,b]["rows"], strict=True)]
        summary[b]["vs_"+a] = stats(pairs)
        summary[b]["prefix_changes"] = sum(ra["native"] != rb["native"] for _, rb, ra in pairs)
    return dict(summary=summary, receipts=hashes, plan=digest((path/"plan.json").read_bytes()))


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    result = report(directory)
    target = directory/"summary.json"
    if target.exists():
        assert json.loads(target.read_bytes()) == result
    else:
        with target.open("x", encoding="utf8") as output:
            json.dump(result, output, indent=2)
    for key, item in result["summary"].items():
        print(key, item["total"], item["peak_mib"], item["write_ms"])
