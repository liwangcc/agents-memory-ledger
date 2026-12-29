"""A probe of pairs nobody trains on, from records of the product's readings: of the half that picks alone (PICK.md).
    python probe.py <plan.json of pick_hard.py> <out.jsonl> [old messages a set, 60]
One pair a line for fit_hard.py --probe: q, doc, y, was, set. Of the new sets every labelled reading of the message alone and behind the reply; of the old ones a draw."""
import json, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent / "push-context-20261224"), str(HERE.parents[1] / "recall")]
from mix_hard import doc
from pick import half
from replay import load


def main(plan, out, most="60"):
    plan = json.loads(Path(plan).read_text(encoding="utf-8")); rows = []
    for key, s in plan["sets"].items():
        read = {k: v for r in s["records"] for k, v in load(str(Path(plan["root"]) / "e0" / f"{r}.jsonl")).items()}; some = [(st, m) for st in json.loads(Path(s["path"]).read_text(encoding="utf-8"))[s["name"]] for m in st["messages"] if m["id"] in read and not m.get("skip") and (st["store"][-2:] in s["pick"] if s["kind"] == "new" else half(m, key))]
        if s["kind"] == "old": some = random.Random(key).sample(some, min(int(most), len(some)))
        for st, m in some:
            marks = m.get("labels") or {**{f: "yes" for f in m["right"]}, **{f: "unsure" for f in m.get("unsure", [])}}; seen = set()
            for channel, text, f, rank, words, fits, was, lift in read[m["id"]]["reads"]:
                v = marks.get(f, None if m.get("labels") else "no"); y = {"yes": 1, "ctx": 1 if channel == "after" else None, "no": 0, "trap": 0 if channel == "after" else None}.get(v)
                if channel not in ("whole", "after") or y is None or (text, f) in seen: continue
                seen.add((text, f)); rows.append(dict(q=text, doc=doc(st["facts"][f]), y=y, was=was, set=("new " if s["kind"] == "new" else "old ") + key, id=m["id"]))
    Path(out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n"); print(len(rows), "pairs", {k: (sum(r["y"] for r in rows if r["set"] == k), sum(1 - r["y"] for r in rows if r["set"] == k)) for k in dict.fromkeys(r["set"] for r in rows)})


if __name__ == "__main__": main(*sys.argv[1:])
