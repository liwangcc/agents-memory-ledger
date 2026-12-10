"""Count normalized text matches in the full J-T store without emitting evaluation text."""

import argparse
from collections import Counter
import json
from pathlib import Path
import unicodedata


def normalized(text):
    folded = unicodedata.normalize("NFC", text.casefold())
    return "".join(c for c in folded if not c.isspace() and not unicodedata.category(c).startswith("P"))


def counts(items, reference):
    return {"matched_items": sum(s in reference for s in items),
            "matching_combinations": sum(reference[s] for s in items)}


def audit(race):
    probe = json.loads((race / "round2/task_probe.json").read_bytes())
    stores = json.loads((race / "pack/stores.json").read_bytes())
    tasks = [r for r in probe["tasks"] + probe["none"] if r["id"] != "T12"]
    facts = stores[probe["store"]]["facts"]
    if len(tasks) != 35:
        raise ValueError("Expected 35 queries other than T12")
    source = {"remaining_queries": [normalized(r["q"]) for r in tasks],
              "all_store_fact_bodies": [normalized(f["content"]) for f in facts]}
    queries, retained, bodies = [], [], []
    for n in range(1, 31):
        if n % 10 == 0:
            continue
        lib = json.loads((race / f"finetune/data/lib_{n:02d}.json").read_bytes())
        for i, (_, q, _) in enumerate(lib["msgs"]):
            queries.append(normalized(q))
            if (n, i) != (5, 18):
                retained.append(normalized(q))
        bodies.extend(normalized(text) for _, text, _ in lib["facts"])
    if (len(queries), len(retained), len(bodies)) != (972, 971, 648):
        raise ValueError("Unexpected training library inventory")
    refs = {"original_queries": queries, "retained_queries": retained, "fact_bodies": bodies}
    return dict(normalization="casefold, NFC, remove Unicode whitespace and all P* punctuation; full-string equality",
                store=probe["store"], train_libraries=27, reference_counts={k: len(v) for k, v in refs.items()},
                comparisons={k: {"n": len(v), **{n: counts(v, Counter(x)) for n, x in refs.items()}}
                             for k, v in source.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--recall-race", type=Path, default=Path(__file__).resolve().parents[2] /
                        "hermes-optimization/memory/recall-race")
    args = parser.parse_args()
    report = audit(args.recall_race)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report, indent=2))
