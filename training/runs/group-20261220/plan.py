"""Deterministic, per-query groups. No new pair, held-out row, or cross-query negative."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "results/recall-candidates-20261220"
PLAN = OUT / "plan.json"


def digest(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, separators=(",", ":"),
                                     sort_keys=True).encode()).hexdigest()


def group_key(key):
    source, _, tail = key.partition("/")
    if source.startswith("lib_"):
        return "history", key.rsplit("/", 1)[0]
    if source == "scenario-v1":
        return "B2", key.rsplit("/", 1)[0]
    if source == "task-v2":
        return source, key
    assert source == "new-20261218", source
    if tail.endswith(("/fact", "/other")):
        return "new-second", key.rsplit("/", 1)[0]
    return ("new-bridge" if tail.endswith("/bridge") else "new-single"), key


def groups(rows):
    result = defaultdict(list)
    for i, row in enumerate(rows):
        result[group_key(row.key)].append(i)
    return result


def stats(rows):
    sources = defaultdict(list)
    for (source, _), ids in groups(rows).items():
        sources[source].append(ids)
    return {s: dict(pairs=sum(map(len, query)), queries=len(query),
                    multi=sum(len(ids) > 1 for ids in query),
                    mixed=sum(len({rows[i].target for i in ids}) == 2 for ids in query),
                    sizes=dict(sorted(Counter(map(len, query)).items()))) for s, query in sources.items()}


def batches(rows, epoch):
    rng = random.Random(epoch)
    units = []
    for ids in groups(rows).values():
        yes, no = ([i for i in ids if rows[i].target == label] for label in (1, 0))
        rng.shuffle(yes)
        rng.shuffle(no)
        if len(ids) <= 16:
            parts = [yes + no]
        else:
            assert len(ids) <= 32
            # Keep the 24-candidate libraries near the original step count (16 + 8).
            left = min(16, max(1, round(16 * len(yes) / len(ids)))) if yes else 0
            left = max(left, 16-len(no))
            if len(yes) > 1 and len(no) > 1:
                left = min(15, len(yes)-1, left)
            parts = [yes[:left] + no[:16-left], yes[left:] + no[16-left:]]
        for part in parts:
            rng.shuffle(part)
            units.append(part)
    rng.shuffle(units)
    units.sort(key=lambda x: -len(x))
    by_free = defaultdict(list)
    for unit in units:
        fit = next((k for k in range(len(unit),17) if by_free[k]), None)
        batch = by_free[fit].pop() if fit else []
        batch.append(unit)
        by_free[16-sum(map(len, batch))].append(batch)
    plan = [b for k in sorted(by_free) for b in by_free[k]]
    for b in plan:
        rng.shuffle(b)
    rng.shuffle(plan)
    assert all(1 <= sum(map(len, b)) <= 16 for b in plan)
    assert sorted(i for b in plan for unit in b for i in unit) == list(range(len(rows)))
    return plan


def details(rows, plans):
    return [dict(epoch=e, steps=len(plan), batches=dict(Counter(sum(map(len, b)) for b in plan)),
                 ranked_chunks=sum(len({rows[i].target for i in unit}) == 2 for b in plan for unit in b),
                 sha256=digest([[[rows[i].key for i in unit] for unit in b] for b in plan]))
            for e, plan in enumerate(plans, 1)]


if __name__ == "__main__":
    import recall_20261218 as old
    from scenario_keywords import save
    answers, rows, _, _, data = old.inputs("2b")
    train, dev = ([r for r in rows if r.dev == flag] for flag in (False, True))
    raw = {}
    for split, subset in (("train", train), ("dev", dev)):
        for ids in groups(subset).values():
            if len(ids) > 1:
                prompts = answers.tokenizer.batch_decode([subset[i].ids for i in ids], skip_special_tokens=False,
                                                        clean_up_tokenization_spaces=False)
                assert len({p.split("\n<Document>: ",1)[0] for p in prompts}) == 1
        raw[split] = stats(subset)
        print(split, raw[split])
    raw["schedule"] = details(train, [batches(train, i) for i in range(3)])
    raw["encoded"] = data["encoded_rows_sha256"]
    print(raw["schedule"])
    save(HERE / "work/groups.json", raw)
