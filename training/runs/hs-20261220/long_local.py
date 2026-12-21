"""hs-rerank-1 on the long-conversation pools, on this machine. Stage 1's own pools and teacher scores stayed on the
3080, so this is a first reading of the long pools alone, not the stage-2 candidate.

    long_local.py make                       work/long-local/pools.json and teacher_scores.json in train_hs.py's
                                             format: 20 stores to train on, pilot2 to judge by; the teacher is the
                                             bare 2B base as scored on 2026-12-21 (long-20261221/work/). No GPU.
    long_local.py train <H1|H2> <hs dir>     three epochs into work/long-local/<arm>/ (inside WSL)
    long_local.py read <H1|H2>               per epoch, on pilot2: whose first place is the writer's evidence

train_hs.py is used as committed; only the device name it insists on is replaced with this machine's.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
STORES = RUNS.parent / "recall/long-20261220"
BUILT, OUT = RUNS / "long-20261221/work", HERE / "work/long-local"


def make():
    pools, scores = (json.loads((BUILT / n).read_text(encoding="utf-8")) for n in ("pools.json", "scores.json"))
    data, teacher = {"train": [], "dev": []}, {"train": {}, "dev": {}}
    for folder, split in (("stores", "train"), ("pilot2", "dev")):
        for path in sorted((STORES / folder).glob("*.json")):
            store = json.loads(path.read_text(encoding="utf-8-sig"))
            turns = {t["id"]: t for t in store["turns"]}
            for q in store["questions"]:
                key = f"{store['id']}/{q['id']}"
                if key == "en-chat-02/q25":  # no model and no teacher picked the writer's evidence
                    continue
                labels = [int(i in q["evidence"]) for i in pools[key]]
                data[split].append(dict(
                    qid=key, q=q["question"], lang=store["lang"], labels=labels, has_orig_pos=any(labels),
                    docs=[f"{turns[i]['date']} {turns[i]['speaker']}: {turns[i]['text']} {turns[i].get('note', '')}".strip()
                          for i in pools[key]]))
                teacher[split][key] = scores["base"][key]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pools.json").write_bytes(json.dumps(data, ensure_ascii=False).encode("utf-8"))
    teacher["pools_sha256"] = hashlib.sha256((OUT / "pools.json").read_bytes()).hexdigest()
    (OUT / "teacher_scores.json").write_bytes(json.dumps(teacher).encode("utf-8"))
    first = lambda item, by: item["labels"][max(range(len(by)), key=lambda i: (by[i], -i))]
    for split, items in data.items():
        asked = [x for x in items if x["has_orig_pos"]]
        print(split, len(items), "pools,", sum(len(x["docs"]) for x in items), "pairs | teacher first place is evidence:",
              sum(first(x, teacher[split][x["qid"]]) for x in asked), "of", len(asked),
              "| original hs:", sum(first(x, scores["hs"][x["qid"]]) for x in asked))


def train(arm, hs_dir):
    import torch
    import train_hs

    train_hs.DEVICE = torch.cuda.get_device_name()
    train_hs.train_arm(arm, OUT, Path(hs_dir), train_hs.SHARED["full_epochs"], OUT / arm, None)


def read(arm):
    for path in sorted((OUT / arm).rglob("*.json")):
        got = json.loads(path.read_text(encoding="utf-8"))
        for epoch in got.get("epochs_log", []) if isinstance(got, dict) else []:
            print(path.name, json.dumps({k: v for k, v in epoch.items() if not isinstance(v, (list, dict))})[:400])


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    {"make": make, "train": train, "read": read}[sys.argv[1]](*sys.argv[2:])
