"""The sets of play.py with a set's stores put into one: eight projects of one person's, not one, so that what is closest may be another project's.

    python big.py <sets.json> <out.json>        a fact of another store is called <store>/<fact>, and nobody labelled it"""
import json, sys
from pathlib import Path


def main(sets, out):
    made = {}
    for name, stores in json.loads(Path(sets).read_text(encoding="utf-8")).items():
        of = lambda s, f: f"{s['store']}/{f}"
        ms = [{**m, "right": [of(s, f) for f in m["right"]], "own": [of(s, f) for f in m.get("own") or ()],
               **({"labels": {of(s, f): v for f, v in m["labels"].items()}} if m.get("labels") else {})} for s in stores for m in s["messages"]]
        made[name] = [dict(store="all", facts={of(s, f): v for s in stores for f, v in s["facts"].items()}, messages=ms)]
        print(name, len(made[name][0]["facts"]), "facts,", len(ms), "messages")
    Path(out).write_text(json.dumps(made, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__": main(*sys.argv[1:])
