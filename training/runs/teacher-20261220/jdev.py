"""The same teacher question on J-dev: Chinese and Russian facts, about ten candidates a question. Repo root.

  jdev.py make          work/jdev-batch-00.json (answerable questions, shuffled candidates, no labels) and its key
  jdev.py score <who>   work/jdev-<who>/answer-00.json against the bare 2B base, by the language of the question
"""
import collections
import json
import random
import re
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parent / "work"
JDEV = Path("benchmarks/results/scenario-v1/b1/jdev.json")
SCORES = Path("training/runs/pipeline-20261219/work/scores.jsonl")


def rows():
    """Answerable questions whose pool holds a target: ranking cannot be judged on the others."""
    return [r for r in json.loads(JDEV.read_bytes()) if set(r["targets"]) & {d["key"] for d in r["docs"]}]


def make():
    batch, key = [], {}
    for r in rows():
        docs = r["docs"][:]
        random.Random(r["key"]).shuffle(docs)  # the file keeps them in retrieval order
        key[r["key"]] = [d["key"] for d in docs]
        batch.append(dict(id=r["key"], question=r["q"],
                          candidates=[dict(n=i, text=d["doc"]) for i, d in enumerate(docs, 1)]))
    (WORK / "jdev-batch-00.json").write_text(json.dumps(batch, ensure_ascii=False), encoding="utf-8")
    (WORK / "jdev-key.json").write_text(json.dumps(key, ensure_ascii=False), encoding="utf-8")
    print(len(batch), "questions,", sum(len(v) for v in key.values()), "candidates")


def score(who):
    key = json.loads((WORK / "jdev-key.json").read_text(encoding="utf-8"))
    answers = json.loads((WORK / f"jdev-{who}/answer-00.json").read_text(encoding="utf-8"))
    base = {}
    for line in SCORES.open(encoding="utf-8"):
        s = json.loads(line)
        if s["g"] == "i2b-base" and str(s["q"]).startswith("jdev/"):
            base[s["q"][5:]] = min(zip(s["s"], s["d"]), key=lambda p: (-p[0], p[1]))[1]  # ties by ID, as elsewhere
    table = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
    for r in rows():
        q, target = r["key"], set(r["targets"])
        ranked = answers.get(q, [])
        assert len(set(ranked)) == len(ranked) and all(1 <= n <= len(key[q]) for n in ranked), q
        t, b = bool(ranked) and key[q][ranked[0] - 1] in target, base[q] in target
        tongue = "zh" if re.search("[一-鿿]", r["q"]) else "ru" if re.search("[Ѐ-ӿ]", r["q"]) else "en"
        for name in (tongue, "all"):
            for i, x in enumerate((1, t, b, t and not b, b and not t)):
                table[name][i] += x
    for name in ("zh", "ru", "en", "all"):
        print(who, name, dict(zip(("questions", "teacher", "base", "teacher_only", "base_only"), table[name])))


if __name__ == "__main__":
    make() if sys.argv[1] == "make" else score(sys.argv[2])
