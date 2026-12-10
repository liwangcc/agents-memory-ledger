"""Reproduce the ordered deduplication and count-only audit for the December writer comparison."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from near_twins import grams, twins


def ordered_dedup(rows):
    retained = []
    postings = defaultdict(list)
    sizes = {}
    for i, row in enumerate(rows):
        own = grams(row["text"])
        same = Counter(j for g in own for j in postings[row["label"], g])
        if any(2 * shared >= len(own) + sizes[j] - shared for j, shared in same.items()):
            continue
        retained.append(i)
        sizes[i] = len(own)
        for g in own:
            postings[row["label"], g].append(i)
    return retained


def describe(path):
    raw = path.read_bytes()
    lines = raw.splitlines()
    rows = [json.loads(line) for line in lines]
    counts = Counter(r["label"] for r in rows)
    found = {label: twins([r["text"] for r in rows if r["label"] == label]) for label in counts}
    lengths = defaultdict(list)
    openings = Counter()
    for r in rows:
        words = re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", r["text"])
        en = r["lang"] == "en"
        lengths[r["lang"]].append(len(words) if en else len(r["text"]))
        openings[r["label"], " ".join(words[:2]).casefold() if en else r["text"][:2]] += 1
    return rows, dict(path=path.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(raw).hexdigest(),
                      lines=len(lines), labels=counts, kinds=Counter(r["kind"] for r in rows),
                      twins=found, twin_rate=sum(found.values()) / len(rows),
                      languages=Counter(r["lang"] for r in rows),
                      max_same_label_opening=max(openings.values()),
                      length={k: dict(min=min(v), max=max(v), mean=round(sum(v)/len(v), 2),
                                      outside=sum(not (6 <= n <= 25 if k == "en" else 8 <= n <= 60) for n in v))
                              for k, v in lengths.items()})


def check_supplement(rows, info):
    pairs = defaultdict(list)
    for r in rows:
        pairs[r["pair"]].append(r)
    kinds = info["kinds"]
    allowed = {"keep": {"fact_project", "fact_user", "put_off", "result"},
               "plain": {"world_fact", "turn_instruction", "just_happened"}}
    info["domains_per_group"] = []
    for lo, hi in ((1, 80), (81, 160), (161, 200)):
        domains = Counter(r["domain"] for r in rows if lo <= r["pair"] <= hi and r["label"] == "keep")
        info["domains_per_group"].append(dict(count=len(domains), largest=max(domains.values(), default=0)))
    info["hard_checks"] = dict(
        valid_jsonl_400=len(rows) == info["lines"] == 400,
        numbered_pairs=set(pairs) == set(range(1, 201)),
        one_each=all(len(v) == 2 and {x["label"] for x in v} == {"keep", "plain"} for v in pairs.values()),
        same_language=all(len({x["lang"] for x in v}) == 1 and v[0]["lang"] in {"en","zh","mixed"} for v in pairs.values()),
        kind_counts=([kinds["world_fact"], kinds["fact_user"] + kinds["fact_project"], kinds["turn_instruction"],
                      kinds["put_off"], kinds["just_happened"], kinds["result"]] == [80,80,80,80,40,40]
                     and all(r["kind"] in allowed.get(r["label"], ()) for r in rows)),
        single_line_text=all(r["text"].strip() and len(r["text"].splitlines()) == 1 for r in rows),
        twins_at_most_3_percent=info["twin_rate"] <= .03)


def main():
    sys.path.insert(0, str(ROOT / "training"))
    from train import keep_split

    src = HERE / "sentences.jsonl"
    raw_lines = src.read_bytes().splitlines()
    kept = ordered_dedup([json.loads(s) for s in raw_lines])
    dedup = HERE / "sentences-dedup-20261209.jsonl"
    content = b"".join(raw_lines[i] + b"\n" for i in kept)
    if dedup.exists():
        assert dedup.read_bytes() == content
    else:
        dedup.write_bytes(content)

    files, parts = {}, {}
    for name, path in (("sentences", src), ("corrections", HERE / "corrections.jsonl"),
                       ("paired", HERE / "paired-20261209.jsonl"), ("dedup", dedup),
                       ("G", HERE / "supplement-20261209-gpt.jsonl"), ("Q", HERE / "supplement-20261209-qwen.jsonl")):
        parts[name], files[name] = describe(path)
        if name in ("G", "Q"):
            check_supplement(parts[name], files[name])
    histogram = Counter((r["label"], r["kind"]) for r in parts["dedup"])
    d = files["dedup"]
    d.update(keep_correction=histogram["keep", "correction"], plain_question=histogram["plain", "question"])
    d["expected_counts_match"] = ([d["lines"], d["labels"]["keep"], d["labels"]["plain"], d["keep_correction"],
                                   d["plain_question"]] == [2394,803,1591,66,181])
    parts["original"] = parts["sentences"] + parts["corrections"] + parts["paired"]
    train_texts, dev_texts = set(), set()
    counts = {}
    for part in ("original", "G", "Q"):
        rows = parts[part]
        dev, groups = keep_split(rows)
        counts[part] = dict(train=len(rows)-len(dev), dev=len(dev), groups=groups)
        if part == "original":
            subset = set(kept) | set(range(4000, len(rows)))
            counts["dedup_base"] = dict(train=len(subset-dev), dev=len(subset & dev))
        for i, row in enumerate(rows):
            text = " ".join(unicodedata.normalize("NFKC", row["text"]).casefold().split())
            (dev_texts if i in dev else train_texts).add(text)
    done = (HERE / "supplement-20261209-qwen.done").read_text(encoding="utf-8-sig").splitlines()
    model, expected_sha = [s.strip() for s in done if s.strip()]
    files["Q"].update(model=model, done_sha256=expected_sha, done_matches=expected_sha == files["Q"]["sha256"])
    spec = HERE / "supplement-spec-20261209.md"
    report = dict(files=files, splits=counts, cross_candidate_train_dev_texts=len(train_texts & dev_texts),
                  spec=dict(path=spec.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(spec.read_bytes()).hexdigest(),
                            lines=len(spec.read_bytes().splitlines())))
    (HERE / "writer-audit-20261209.json").write_bytes((json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode())
    print("dedup", d["labels"], d["keep_correction"], d["plain_question"], d["expected_counts_match"])
    print("split", counts, "conflicting texts", report["cross_candidate_train_dev_texts"])
    for arm in ("G","Q"):
        print(arm, files[arm]["hard_checks"], files[arm]["sha256"])
    print("Hermes", model, files["Q"]["done_matches"])


if __name__ == "__main__":
    main()
