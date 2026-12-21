"""L-A1 against the long-conversation training stores: shared names and shared runs of text. Counts and ids only.

Run from the repo root: overlap.py. A run is 12 Chinese characters or 8 English words in a row.
"""
import json
import re
from collections import Counter
from pathlib import Path

from blind import CUSTODY

TRAINING = [Path("training/recall/long-20261220") / folder for folder in ("pilot", "pilot2", "stores")]


def runs(text):
    text = text.lower()
    words = re.findall(r"[a-z0-9']+", text)
    out = {" ".join(words[i:i + 8]) for i in range(len(words) - 7)}
    for han in re.findall(r"[一-鿿]+", text):
        out |= {han[i:i + 12] for i in range(len(han) - 11)}
    return out


def texts(lib):
    for t in lib["turns"]:
        yield lib["id"], "turn", t["text"] + " " + t.get("note", "")
    for q in lib["questions"]:
        yield lib["id"], "question", q["question"]


def load(folder):
    return [json.loads(p.read_text(encoding="utf-8-sig")) for p in sorted(folder.glob("*-*-*.json"))]


if __name__ == "__main__":
    training = [lib for folder in TRAINING for lib in load(folder)]
    seen, names = set(), set()
    for lib in training:
        names |= set(lib["people"]) - {"Assistant"}
        for _, _, text in texts(lib):
            seen |= runs(text)
    hits = Counter()
    for lib in load(CUSTODY):
        hits[lib["id"], "names shared"] += len(set(lib["people"]) & names)
        for _, kind, text in texts(lib):
            hits[lib["id"], kind + "s sharing a run"] += bool(runs(text) & seen)
    print(len(training), "training libraries,", len(seen), "runs")
    for key in sorted(hits):
        print(*key, hits[key])
