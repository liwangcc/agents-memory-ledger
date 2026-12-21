"""L-A1 blind labelling: hand out the libraries without their keys, then count where the labeller disagrees.

Run from the repo root. Prints counts and ids, never text.

  blind.py make    custody folder -> private/blind/<id>.json (turns and bare questions)
  blind.py merge   private/labels/<id>.json against the author's key; the questions to adjudicate go to
                   <custody>/review/review.json with their text, for the user to read
  blind.py settle  the user's ruling of 2026-12-21: a turn either side marked as evidence counts. The author's
                   files move to <custody>/author/, the labels to <custody>/labels/; prints the new hashes
"""
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CUSTODY = Path(r"D:\env-new\claude-home\projects\C--aiprojects-agents-memory-ledger\memory\long-acceptance-1")


def libraries():
    return [json.loads(p.read_text(encoding="utf-8-sig")) for p in sorted(CUSTODY.glob("*-*-*.json"))]


def make():
    out = HERE / "private/blind"
    out.mkdir(parents=True, exist_ok=True)
    for lib in libraries():
        bare = dict(id=lib["id"], turns=lib["turns"],
                    questions=[dict(id=q["id"], question=q["question"]) for q in lib["questions"]])
        (out / f"{lib['id']}.json").write_text(json.dumps(bare, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(libraries()), "libraries written without answers, evidence, near, stale or question types")


def merge():
    review, total = [], Counter()
    for lib in libraries():
        path = HERE / f"private/labels/{lib['id']}.json"
        if not path.exists():
            print(lib["id"], "no labels yet")
            continue
        labels, known, row = json.loads(path.read_text(encoding="utf-8-sig")), {t["id"] for t in lib["turns"]}, Counter()
        turns = {t["id"]: t for t in lib["turns"]}
        assert set(labels) == {q["id"] for q in lib["questions"]}, lib["id"] + ": question ids differ"
        for q in lib["questions"]:
            said, key = set(labels[q["id"]]["evidence"]), set(q["evidence"])
            assert said <= known, f"{lib['id']}/{q['id']}: unknown turn"
            verdict = ("same" if said == key else "both empty" if not said and not key else
                       "overlap" if said & key else "labeller found none" if not said else
                       "author says none" if not key else "different")
            verdict = "same" if verdict == "both empty" else verdict
            row[verdict] += 1
            if verdict != "same":  # overlap too: 42 of the first 54 were a turn the author had marked near
                review.append(dict(library=lib["id"], question=q["id"], type=q["type"], verdict=verdict,
                                   labeller_counts_a_near_turn=bool(said & set(q["near"])),
                                   text=q["question"], author_answer=q["answer"],
                                   labeller_answer=labels[q["id"]].get("answer"),
                                   author_evidence=[turns[i] for i in q["evidence"]],
                                   labeller_evidence=[turns[i] for i in sorted(said)]))
        total.update(row)
        print(lib["id"], dict(row))
    (CUSTODY / "review").mkdir(exist_ok=True)
    (CUSTODY / "review/review.json").write_text(json.dumps(review, ensure_ascii=False, indent=1), encoding="utf-8")
    print("all", dict(total), "| to adjudicate:", len(review))


def settle():
    for folder in ("author", "labels"):
        (CUSTODY / folder).mkdir()  # fails when already settled
    for path in sorted(CUSTODY.glob("*-*-*.json")):
        lib = json.loads(path.read_text(encoding="utf-8-sig"))
        source = HERE / f"private/labels/{lib['id']}.json"
        labels, order, changed = json.loads(source.read_text(encoding="utf-8-sig")), [t["id"] for t in lib["turns"]], 0
        for q in lib["questions"]:
            key, said = set(q["evidence"]), set(labels[q["id"]]["evidence"])
            assert key == said or key & said, f"{lib['id']}/{q['id']}: no common turn, that one needs a reader"
            assert not (key | said) & set(q.get("stale", [])), f"{lib['id']}/{q['id']}: evidence marked stale"
            changed += bool(said - key)
            q["evidence"] = sorted(key | said, key=order.index)
            q["near"] = [i for i in q["near"] if i not in said]
        shutil.copy2(path, CUSTODY / "author" / path.name)
        shutil.move(source, CUSTODY / "labels" / path.name)  # another drive: rename cannot
        path.write_text(json.dumps(lib, ensure_ascii=False, indent=1), encoding="utf-8")
        print(lib["id"], "questions with added evidence:", changed, "| sha256",
              hashlib.sha256(path.read_bytes()).hexdigest()[:12])


if __name__ == "__main__":
    {"make": make, "merge": merge, "settle": settle}[sys.argv[1]]()
