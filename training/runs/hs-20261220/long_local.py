"""hs-rerank-1 distilled on this machine: stage 2 (stage 1's pools plus the long-conversation pools), and before
it a first reading of the long pools alone.

    long_local.py make                       work/long-local/ and work/stage2/, each with pools.json and
                                             teacher_scores.json in train_hs.py's format. long-local: 20 stores to
                                             train on, pilot2 to judge by, the teacher the bare 2B base as scored on
                                             2026-12-21 (long-20261221/work/). stage2: stage 1's own train and dev
                                             pools (work/pools.json, back from the 3080) with those added. No GPU.
    long_local.py train <root> <H1|H2> <hs dir>   three epochs into work/<root>/<arm>/ (inside WSL)
    long_local.py read <root> <H1|H2>        per epoch, the trainer's own dev figures
    long_local.py parts <H1|H2> <hs dir>     stage 2 only: the original hs and each epoch on the two halves of the
                                             dev pools apart, stage 1's and the long ones (inside WSL)

train_hs.py is used as committed; only the device name it insists on is replaced with this machine's.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
STORES = RUNS.parent / "recall/long-20261220"
BUILT, WORK = RUNS / "long-20261221/work", HERE / "work"
OUT = WORK / "long-local"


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
    first_pools, first_teacher = (json.loads((WORK / n).read_bytes()) for n in ("pools.json", "teacher_scores.json"))
    both = {s: first_pools[s] + data[s] for s in data}, {s: {**first_teacher[s], **teacher[s]} for s in data}
    for folder, (pools_, teacher_) in (("long-local", (data, teacher)), ("stage2", both)):
        (WORK / folder).mkdir(parents=True, exist_ok=True)
        (WORK / folder / "pools.json").write_bytes(json.dumps(pools_, ensure_ascii=False).encode("utf-8"))
        teacher_["pools_sha256"] = hashlib.sha256((WORK / folder / "pools.json").read_bytes()).hexdigest()
        (WORK / folder / "teacher_scores.json").write_bytes(json.dumps(teacher_).encode("utf-8"))
        print(folder, {s: (len(v), sum(len(x["docs"]) for x in v)) for s, v in pools_.items()}, "pools.json sha256",
              teacher_["pools_sha256"], "teacher_scores.json sha256",
              hashlib.sha256((WORK / folder / "teacher_scores.json").read_bytes()).hexdigest())
    first = lambda item, by: item["labels"][max(range(len(by)), key=lambda i: (by[i], -i))]
    for split, items in data.items():
        asked = [x for x in items if x["has_orig_pos"]]
        print(split, len(items), "pools,", sum(len(x["docs"]) for x in items), "pairs | teacher first place is evidence:",
              sum(first(x, teacher[split][x["qid"]]) for x in asked), "of", len(asked),
              "| original hs:", sum(first(x, scores["hs"][x["qid"]]) for x in asked))


def train(root, arm, hs_dir):
    import torch
    import train_hs

    train_hs.DEVICE = torch.cuda.get_device_name()
    train_hs.train_arm(arm, WORK / root, Path(hs_dir), train_hs.SHARED["full_epochs"], WORK / root / arm, None)


KEEP = ("top20_keep_teacher_top5_gt20", "hs_top1_in_teacher_top3", "orig_label_top1_hit")


def read(root, arm):
    for epoch in json.loads((WORK / root / arm / "manifest.json").read_text(encoding="utf-8"))["epochs_log"]:
        dev = epoch["dev"]
        print(arm, "epoch", epoch["epoch"], {part: {k: round(dev[part][k], 4) for k in KEEP} for part in ("zh_en", "zh", "en")})


def parts(arm, hs_dir):
    import train_hs
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    root = WORK / "stage2"
    dev = json.loads((root / "pools.json").read_bytes())["dev"]
    teacher = json.loads((root / "teacher_scores.json").read_bytes())["dev"]
    halves = {"stage 1 dev": [x for x in dev if "source" in x], "long dev": [x for x in dev if "source" not in x]}
    for name, folder in [("original", Path(hs_dir))] + [(p.name, p) for p in sorted((root / arm).glob("epoch-*"))]:
        model = AutoModelForSequenceClassification.from_pretrained(folder).to("cuda")
        scores = train_hs.score_pairs_eval(model, AutoTokenizer.from_pretrained(folder), dev, "cuda")
        for half, items in halves.items():
            got = train_hs.eval_dev_metrics(items, teacher, scores)
            print(arm, name, "|", half, {part: {k: round(got[part][k], 4) for k in KEEP} for part in ("zh_en", "zh", "en")})
        del model


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    {"make": make, "train": train, "read": read, "parts": parts}[sys.argv[1]](*sys.argv[2:])
