"""rules.py's rule as the product has it (the closest to the act, so many a turn), over its numbers.

    python grid.py <sets.json> <set> <record of what the product gave> <read_acts' record>"""
import json, sys
from pathlib import Path
from rules import added, interval, load, tell


def main(sets, name, gave, acts):
    ms = {m["id"]: m for s in json.loads(Path(sets).read_text(encoding="utf-8"))[name] for m in s["messages"] if not m.get("skip")}; gave, acts = load(gave), load(acts); ids = [i for i in ms if i in gave and i in acts]
    held = {i: set(gave[i]["given"]) for i in ids}; g = [ms[i].get("session") or ms[i].get("group") or i for i in ids]; n0 = [tell(ms[i], held[i]) for i in ids]
    print(f"{name}: {len(ids)} messages, {sum(bool(acts[i]['acts']) for i in ids)} with acts, needed {sum(len(ms[i]['right']) for i in ids)}; given right {sum(x[0] for x in n0)}, wrong {sum(x[1] for x in n0)}, not known {sum(x[2] for x in n0)}")
    for close in (1, 2, 3, 5):
        for bar in (-3, -2, -1.5, -1, -.5, 0, 1):
            for most in ((2,) if (close, bar) != (3, -1) else (1, 2, 3)):
                d = [tell(ms[i], added(acts[i], held[i], close=close, bar=bar, most=most)) for i in ids]
                print(f"  closest {close}, bar {bar:+.1f}, most {most}: " + ", ".join(f"{w} {sum(x[k] for x in d):+d} {interval([x[k] for x in d], g)}" for k, w in enumerate(("right", "wrong", "not known"))))


if __name__ == "__main__": main(*sys.argv[1:])
