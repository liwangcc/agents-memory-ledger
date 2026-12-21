"""Does a teacher pick the turns the writer marked? Counts only, never text. Run from the repo root.

  agree.py make [folder] [tag]         pools for every answerable question, 20 a file ->
                                       teacher-20261220/work/<tag>batch-NN.json
  agree.py score <who> [folder] [tag]  work/<tag><who>/answer-*.json against the writer's evidence, by store and type

folder is pilot (round one) or pilot2, tag long- or long2-. With plain- the candidates go out without the note.

A pool is the writer's evidence, near and stale turns, the 20 turns sharing most words with the question, and random
turns up to 35. shortcut: word overlap stands in for the product's BGE-M3 and BM25 pool, which needs the GPU; rebuild
the pools with the product's retrieval before any of this becomes training data.
"""
import collections
import json
import random
import sys
from pathlib import Path

from check import grams

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1] / "runs/teacher-20261220/work"
SIZE, LEXICAL = 35, 20


def stores(folder):
    return [json.loads(p.read_text(encoding="utf-8-sig")) for p in sorted((HERE / folder).glob("*.json"))]


def pools(folder="pilot"):
    """{question key: (question, ordered pool of turns, lexical rank of the best evidence turn)}."""
    out = {}
    for store in stores(folder):
        turns = {t["id"]: t for t in store["turns"]}
        words = {i: grams(t["text"] + " " + t.get("note", "")) for i, t in turns.items()}
        for q in store["questions"]:
            if not q["evidence"]:
                continue
            asked = grams(q["question"])
            by_words = sorted(turns, key=lambda i: (-len(asked & words[i]), i))
            marked = q["evidence"] + q["near"] + q.get("stale", [])
            rng = random.Random(store["id"] + q["id"])
            picked = list(dict.fromkeys(marked + by_words[:LEXICAL]))
            rest = [i for i in turns if i not in picked]
            picked += rng.sample(rest, max(0, SIZE - len(picked)))
            rng.shuffle(picked)
            out[f"{store['id']}/{q['id']}"] = (q, [turns[i] for i in picked],
                                               min(by_words.index(i) for i in q["evidence"]) + 1)
    return out


def make(folder="pilot", tag="long-"):
    batch = [dict(id=key, question=q["question"], candidates=[
        dict(n=n, text=f"{t['date']} {t['speaker']}: {t['text']} {'' if tag == 'plain-' else t.get('note', '')}".strip())
        for n, t in enumerate(pool, 1)]) for key, (q, pool, _) in pools(folder).items()]
    for n in range(0, len(batch), 20):
        (WORK / f"{tag}batch-{n // 20:02d}.json").write_text(json.dumps(batch[n:n + 20], ensure_ascii=False, indent=1),
                                                             encoding="utf-8")
    ranks = [rank for _, _, rank in pools(folder).values()]
    print(len(batch), "questions; best evidence by word overlap alone: first", sum(r == 1 for r in ranks),
          "top 5", sum(r <= 5 for r in ranks), "top 20", sum(r <= 20 for r in ranks))


def score(who, folder="pilot", tag="long-"):
    answers = {}
    for path in sorted((WORK / f"{tag}{who}").glob("answer-*.json")):
        answers.update(json.loads(path.read_text(encoding="utf-8")))
    table = collections.defaultdict(lambda: collections.Counter())
    for key, (q, pool, rank) in pools(folder).items():
        ranked = [pool[n - 1]["id"] for n in answers.get(key, [])]
        proof = set(q["evidence"])
        got = dict(questions=1, first=ranked[:1] != [] and ranked[0] in proof, top5=bool(proof & set(ranked)),
                   all_in_5=proof <= set(ranked), picked_near=ranked[:1] != [] and ranked[0] in q["near"],
                   picked_stale=ranked[:1] != [] and ranked[0] in q.get("stale", []), words_first=rank == 1)
        for name in (key.split("/")[0], q["type"], "all"):
            table[name].update(got)
    for name, row in table.items():
        print(who, name, dict(row))


if __name__ == "__main__":
    make(*sys.argv[2:]) if sys.argv[1] == "make" else score(*sys.argv[2:])
