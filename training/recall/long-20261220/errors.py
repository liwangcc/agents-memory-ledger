"""The training-store questions the small models rank wrong: hand them to the teacher, then count what it says.
Counts and ids only, never text. Run from the repo root.

  errors.py make    every answerable question in stores/ whose evidence reached the pool and where the base or the
                    shipped adapter puts an unmarked turn first -> teacher-20261220/work/long3-batch-NN.json,
                    20 a file, 35 candidates each, shuffled, no labels
  errors.py score   work/long3-qoder-deepseek/answer-*.json -> long-20261221/work/verdicts.json
                    {question: the teacher's five turns, best first} and the counts
  errors.py groups  long-20261221/work/groups.jsonl: one group a question, for training (stores/, 16 turns) and
                    for choosing the epoch (pilot2/, the whole pool); needs verdicts.json

The 35 are the turns the writer marked (evidence, near, stale) that are in the pool, then the three models' own
rankings taken in turn. Pools and scores are the ones the 3080 run left in long-20261221/work/.
"""
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "runs"
BUILT, WORK = RUNS / "long-20261221/work", RUNS / "teacher-20261220/work"
SIZE = 35


def load(folder="stores"):
    pools, scores = (json.loads((BUILT / name).read_text(encoding="utf-8")) for name in ("pools.json", "scores.json"))
    stores = [json.loads(p.read_text(encoding="utf-8-sig")) for p in sorted((HERE / folder).glob("*.json"))]
    asked = {f"{s['id']}/{q['id']}": (s, q) for s in stores for q in s["questions"]}
    ranked = {m: {k: [i for _, i in sorted(zip(scores[m][k], pools[k]), key=lambda x: -x[0])] for k in asked}
              for m in scores}
    ranked["base scores"] = {k: dict(zip(pools[k], scores["base"][k])) for k in asked}
    return asked, pools, ranked


def wrong(asked, pools, ranked):
    """{question: its 35 candidate turn ids in the order the teacher sees them}."""
    out = {}
    for key, (store, q) in asked.items():
        proof = set(q["evidence"])
        if not proof & set(pools[key]) or all(ranked[m][key][0] in proof for m in ("base", "e2")):
            continue
        marked = [i for i in q["evidence"] + q["near"] + q.get("stale", []) if i in pools[key]]
        by_turns = [ranked[m][key][n] for n in range(len(pools[key])) for m in ("base", "e2", "hs")]
        picked = list(dict.fromkeys(marked + by_turns))[:SIZE]
        random.Random(key).shuffle(picked)
        out[key] = picked
    return out


def make():
    asked, pools, ranked = load()
    batch = []
    for key, picked in wrong(asked, pools, ranked).items():
        turns = {t["id"]: t for t in asked[key][0]["turns"]}
        batch.append(dict(id=key, question=asked[key][1]["question"], candidates=[
            dict(n=n, text=f"{turns[i]['date']} {turns[i]['speaker']}: {turns[i]['text']} {turns[i].get('note', '')}".strip())
            for n, i in enumerate(picked, 1)]))
    for n in range(0, len(batch), 20):
        (WORK / f"long3-batch-{n // 20:02d}.json").write_text(json.dumps(batch[n:n + 20], ensure_ascii=False, indent=1),
                                                              encoding="utf-8")
    print(len(batch), "questions in", -(-len(batch) // 20), "files; candidates per question",
          collections.Counter(len(b["candidates"]) for b in batch))


def score():
    asked, pools, ranked = load()
    answers, verdicts, table = {}, {}, collections.Counter()
    for path in sorted((WORK / "long3-qoder-deepseek").glob("answer-*.json")):
        answers.update(json.loads(path.read_text(encoding="utf-8")))
    for key, picked in wrong(asked, pools, ranked).items():
        if key not in answers:
            table["no answer"] += 1
            continue
        q, verdicts[key] = asked[key][1], [picked[n - 1] for n in answers[key]]
        first = verdicts[key][0]
        table["writer's evidence" if first in q["evidence"] else "a turn the writer marked near" if first in q["near"]
              else "a turn the writer marked stale" if first in q.get("stale", [])
              else "the base's or the adapter's unmarked pick" if first in (ranked["base"][key][0], ranked["e2"][key][0])
              else "some other turn"] += 1
        table["writer's evidence in the teacher's five"] += bool(set(verdicts[key]) & set(q["evidence"]))
    (BUILT / "verdicts.json").write_text(json.dumps(verdicts, indent=1), encoding="utf-8")
    print(len(verdicts), "questions; the teacher's first choice is:", dict(table))


def groups():
    """Train: the marked turns in the pool, then the base's own order, to 16. A turn the teacher puts above every
    turn the writer called evidence may be evidence too, so it is left out; a question where the teacher finds none
    of the writer's evidence in its five is left out whole. Dev: the whole pool, minus the one bad question."""
    verdicts, out, table = json.loads((BUILT / "verdicts.json").read_text(encoding="utf-8")), [], collections.Counter()
    for folder, split in (("stores", "train"), ("pilot2", "dev")):
        asked, pools, ranked = load(folder)
        for key, (store, q) in asked.items():
            proof, pool, order = set(q["evidence"]), pools[key], ranked["base"][key]
            if key == "en-chat-02/q25" or (proof and not proof & set(pool)):
                table[split + ": left out, bad question or no evidence in the pool"] += 1
                continue
            doubted = []
            if split == "train" and key in verdicts:
                if not proof & set(verdicts[key]):
                    table["train: left out, the teacher found none of the writer's evidence"] += 1
                    continue
                doubted = verdicts[key][:min(verdicts[key].index(i) for i in proof if i in verdicts[key])]
                table["train: turns left out as possible evidence"] += len(doubted)
            marked = [i for i in q["evidence"] + q.get("stale", []) + q["near"] if i in pool]
            picked = [i for i in dict.fromkeys(marked + order) if i not in doubted]
            turns = {t["id"]: t for t in store["turns"]}
            out.append(dict(key=key, split=split, type=q["type"], q=q["question"], docs=[
                dict(id=i, y=int(i in proof), base=ranked["base scores"][key][i],
                     text=f"{turns[i]['date']} {turns[i]['speaker']}: {turns[i]['text']} {turns[i].get('note', '')}".strip())
                for i in (picked[:16] if split == "train" else picked)]))
            table[split + " groups"] += 1
            table[split + " pairs"] += len(out[-1]["docs"])
            table[split + " groups with a positive"] += any(d["y"] for d in out[-1]["docs"])
    path = BUILT / "groups.jsonl"
    path.write_bytes("".join(json.dumps(g, ensure_ascii=False) + chr(10) for g in out).encode("utf-8"))
    (BUILT / "groups.sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest(), encoding="ascii")
    print(dict(table), "| sha256", (BUILT / "groups.sha256").read_text(encoding="ascii"))


if __name__ == "__main__":
    {"make": make, "score": score, "groups": groups}[sys.argv[1]]()
