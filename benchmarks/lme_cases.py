"""LongMemEval-S user-history track. Never use labels for retrieval."""

import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path

from agents_memory_ledger.engine.holographic.screen import _fact_problem

SHA = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"


def units(sample):
    rejected = Counter()
    facts = {}
    for s, (date, session) in enumerate(zip(sample["haystack_dates"], sample["haystack_sessions"], strict=True)):
        for t, turn in enumerate(session):
            if turn["role"] != "user":
                continue
            body = " ".join(turn["content"].split())
            body = "".join(c for c in body if unicodedata.category(c) != "Cf")
            if not body:
                rejected["empty"] += 1
            for n, pos in enumerate(range(0, len(body), 455)):
                key = f"S{s}T{t}P{n}"
                value = f"{date} User: {body[pos : pos + 455].strip()}"
                issue = _fact_problem(value)
                if issue:
                    rejected[issue.split("(")[0].strip()] += 1
                else:
                    facts[key] = value
    return facts, rejected


def cases(path):
    raw = Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA
    items = [
        x for x in json.loads(raw) if x["question_id"].endswith("_abs") or x["question_type"] == "knowledge-update"
    ]
    assert len(items) == 102
    result = []
    for i, x in enumerate(items):
        facts, rejects = units(x)
        unique = {}
        for k, v in facts.items():
            unique.setdefault(v, k)
        facts = {k: v for v, k in unique.items()}
        unanswerable = x["question_id"].endswith("_abs")
        refs = [
            f"S{s}T{t}"
            for s, session in enumerate(x["haystack_sessions"])
            for t, turn in enumerate(session)
            if turn.get("has_answer")
        ]
        dates = x["haystack_dates"]
        refdates = {k: dates[int(k[1:].split("T")[0])] for k in refs}
        latest = max(refdates, key=lambda k: (refdates[k], int(k.split("T")[1]))) if refs else None
        result.append(
            {
                "project": f"bench{i:03d}",
                "qid": x["question_id"],
                "q": x["question"],
                "date": x["question_date"],
                "facts": facts,
                "excluded": rejects,
                "refs": refs,
                "latest": latest,
                "abstain": unanswerable,
                "answer": x["answer"],
            }
        )
    return result


def run_cases(data, path, search):
    seen = set()
    path = Path(path)
    if path.exists():
        seen = {json.loads(x)["qid"] for x in path.read_text(encoding="utf8").splitlines()}
    with path.open("a", encoding="utf8") as out:
        for i, c in enumerate(data):
            if c["qid"] in seen:
                continue
            ids, ms = search(c["project"], c["facts"], c["q"])
            assert len(set(ids)) == len(ids) <= 5 and all(k in c["facts"] for k in ids)
            out.write(json.dumps({"qid": c["qid"], "shown": ids, "ms": ms, "count": len(c["facts"])}) + "\n")
            out.flush()
            print(i, len(c["facts"]), len(ids), round(ms, 1), flush=True)


if __name__ == "__main__":
    import sys

    d = cases(sys.argv[1])
    print("units", sum(len(x["facts"]) for x in d), "skips", sum((x["excluded"] for x in d), Counter()))
    print("dropped gold turns", sum(not any(k.startswith(r + "P") for k in x["facts"]) for x in d for r in x["refs"]))
    print("duplicates", sum(len(x["facts"]) - len(set(x["facts"].values())) for x in d))
