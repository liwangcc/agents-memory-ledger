"""How templated a file of training sentences is: the share that has a near twin under the same label.

A twin is another sentence of the same label that shares at least half of the two sentences' character 3-grams
(Jaccard >= 0.5; letters only, case folded). Pairs written on purpose are a keep and a plain line, so they do not
count. Counts only: no sentence is printed.

    python benchmarks/near_twins.py training/keeping/supplement-20261209-gpt.jsonl ...
"""
import collections
import json
import re
import sys
from pathlib import Path


def grams(text: str) -> set[str]:
    text = re.sub(r"[\W\d_]+", "", text.lower())
    return {text[i:i + 3] for i in range(len(text) - 2)}


def twins(texts: list[str], at: float = 0.5) -> int:
    """How many of *texts* share at least *at* of their 3-grams with another of them."""
    sets = [grams(text) for text in texts]
    where = collections.defaultdict(list)
    for n, own in enumerate(sets):
        for gram in own:
            where[gram].append(n)
    return sum(any(shared / (len(own) + len(sets[m]) - shared) >= at
                   for m, shared in collections.Counter(m for gram in own for m in where[gram] if m != n).items())
               for n, own in enumerate(sets))


if __name__ == "__main__":
    assert twins(["把后盖打开再合上就能继续打印", "把前盖打开再合上就能继续打印", "今天下午三点开会"]) == 2
    for path in sys.argv[1:]:
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        labelled = collections.defaultdict(list)
        for row in rows:
            labelled[row["label"]].append(row["text"])
        found = sum(twins(texts) for texts in labelled.values())
        print(f"{path}: {len(rows)} sentences, {found} with a twin under the same label ({found / len(rows):.1%})")
