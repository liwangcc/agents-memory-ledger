"""Cloud teacher vs the bare 2B base on the 2026-12-19 wide LoCoMo pool. Run from the repo root.

  teacher.py make <count> <per-batch>   blind batches (no scores, no gold) plus a private key file
  teacher.py score <who>                work/<who>/answer-NN.json against the base, question by question
"""
import hashlib
import json
import random
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parent / "work"  # public benchmark text, git-ignored
OUT = Path("results/rerank-cross-20261219")
SEED = 20261220


def load(path):
    return json.loads(Path(path).read_bytes())


def qid(key):
    return hashlib.sha256(f"locomo/{key}".encode()).hexdigest()[:16]


def gold():
    """shortcut: the labelled fixture sits outside the repo, so the one target is read off the archived ranks.
    Exact only for questions with a single target in the pool that some ranker put in its top five; read the
    fixture instead when the multi-target questions are wanted."""
    pools = load(OUT / "pools/wide.json")["pools"]["locomo"]
    scores = {p.stem: load(p)["scores"]["locomo"] for p in (OUT / "scores/wide").glob("*.json")}
    out = {}
    for line in (OUT / "per-question-wide.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["suite"] != "locomo" or not r["labelled"] or r["targets_in_pool"] != 1:
            continue
        ids, found = pools[r["qid"]], set()
        for group, seen in r["groups"].items():
            if seen["first"]:
                order = [i for _, i in sorted(zip(scores[group][r["qid"]], ids), key=lambda p: (-p[0], p[1]))]
                found.add(order[seen["first"] - 1])
        assert len(found) <= 1, r["qid"]  # one target: every ranker that found it found the same record
        if found:
            out[r["qid"]] = dict(target=found.pop(), base=r["groups"]["i2b-base"]["first"], category=r["category"])
    return out


def make(count, size):
    known = gold()
    text = {qid(r["key"]): r for r in load("training/runs/rerank-cross-20261219/work/wide.json")["locomo"]}
    picked = random.Random(SEED).sample(sorted(known), count)
    key = {}
    for n in range(0, count, size):
        batch = []
        for q in picked[n:n + size]:
            docs = text[q]["docs"][:]
            random.Random(q).shuffle(docs)
            key[q] = [d["key"] for d in docs]
            batch.append(dict(id=q, question=text[q]["q"],
                              candidates=[dict(n=i, text=d["doc"]) for i, d in enumerate(docs, 1)]))
        (WORK / f"batch-{n // size:02d}.json").write_text(json.dumps(batch, ensure_ascii=False, indent=1),
                                                          encoding="utf-8")
    (WORK / "key.json").write_text(json.dumps(key), encoding="utf-8")
    print(len(known), "questions with a known single target,", count, "picked")


def score(who):
    known, key = gold(), load(WORK / "key.json")
    answers = {}
    for path in sorted((WORK / who).glob("answer-*.json")):
        answers.update(load(path))
    both = teacher = base = gained = lost = top5 = base5 = 0
    for q, ranked in answers.items():
        assert q in key and len(set(ranked)) == len(ranked) and all(1 <= n <= len(key[q]) for n in ranked), q
        shown = [key[q][n - 1] for n in ranked[:5]]
        t, b = shown[:1] == [known[q]["target"]], known[q]["base"] == 1
        teacher, base, both = teacher + t, base + b, both + (t and b)
        gained, lost = gained + (t and not b), lost + (b and not t)
        top5, base5 = top5 + (known[q]["target"] in shown), base5 + (known[q]["base"] > 0)
    print(f"questions {len(answers)} of {len(key)}\nfirst place: teacher {teacher}, base {base}, "
          f"teacher only {gained}, base only {lost}\ntop five: teacher {top5}, base {base5}")


if __name__ == "__main__":
    make(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "make" else score(sys.argv[2])
