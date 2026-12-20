"""Summarize store_scale.py receipts: per store size and mode, how often the evidence reached the body, how many
bodies were not evidence, and how often an unanswerable (adversarial) question got an empty body.

    python benchmarks/store_scale_report.py <receipt dir> [<out.json>]

Sizes are pooled by level (the n-th size of each conversation), questions summed across conversations."""
import json
import sys
from collections import defaultdict
from pathlib import Path

LEVELS = ("evidence chunks only", "whole conversation", "+1,000 other chunks", "+2,500 other chunks",
          "all ten conversations")


def measure(rows: list) -> dict:
    answerable = [r for r in rows if r["gold"]]
    adversarial = [r for r in rows if r["category"] == 5]
    return {"questions": len(rows), "answerable": len(answerable), "adversarial": len(adversarial),
            "hits": sum(bool(set(r["gold"]) & set(r["shown"])) for r in answerable),
            "wrong_bodies": sum(len(set(r["shown"]) - set(r["gold"])) for r in rows),
            "bodies": sum(len(r["shown"]) for r in rows),
            "adversarial_empty": sum(not r["shown"] for r in adversarial)}


def main(folder: str, out: str | None = None) -> None:
    receipts = [json.loads(p.read_text("utf-8")) for p in sorted(Path(folder).glob("scale-*.json"))]
    sizes = defaultdict(set)
    for r in receipts:
        sizes[r["conversation"]].add(r["size"])
    level = {(c, s): i for c, ss in sizes.items() for i, s in enumerate(sorted(ss))}
    pooled = defaultdict(lambda: defaultdict(int))
    for r in receipts:
        key = (level[r["conversation"], r["size"]], r["mode"])
        for name, value in measure(r["rows"]).items():
            pooled[key][name] += value
    summary = []
    for (lv, mode), m in sorted(pooled.items()):
        store = sorted(s for (c, s), i in level.items() if i == lv)
        summary.append({"level": lv, "label": LEVELS[lv], "store_sizes": store, "mode": mode,
                        "hit_rate": m["hits"] / m["answerable"], "wrong_per_question": m["wrong_bodies"] / m["questions"],
                        "evidence_share": (m["bodies"] - m["wrong_bodies"]) / m["bodies"] if m["bodies"] else None,
                        "adversarial_empty_rate": m["adversarial_empty"] / m["adversarial"],
                        **{k: m[k] for k in ("questions", "answerable", "hits", "wrong_bodies", "bodies")}})
    print(f"{'level':24s} {'mode':15s} {'stores':12s} {'hit':>6s} {'wrong/q':>8s} {'share':>6s} {'adv empty':>9s}")
    for s in summary:
        print(f"{s['label']:24s} {s['mode']:15s} {'/'.join(map(str, s['store_sizes'])):12s} {s['hit_rate']:6.1%} "
              f"{s['wrong_per_question']:8.2f} {s['evidence_share'] or 0:6.1%} {s['adversarial_empty_rate']:9.1%}")
    if out:
        Path(out).write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    assert measure([{"gold": ["a"], "shown": ["a", "b"], "category": 1},
                    {"gold": [], "shown": [], "category": 5}]) == {
        "questions": 2, "answerable": 1, "adversarial": 1, "hits": 1, "wrong_bodies": 1, "bodies": 2,
        "adversarial_empty": 1}
    main(*sys.argv[1:3])
