"""Inspect the first judge pass on the 11 previously missed latest LongMemEval-S sources."""

import argparse
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import lme_ledger
from lme_cases import cases

from agents_memory_ledger.core import Memory
from agents_memory_ledger.engine.semantic import judged_recall


def trace(items, models):
    # Capture the input and result of the real decision. No evidence labels passed to it.
    original = judged_recall.decide
    recall = Memory.recall
    recorded = []
    expanded = []

    def observe(facts, base, words, ask, tau, cap, addable):
        checks = {}

        def check(i):
            checks[i] = addable(i)
            return checks[i]

        shown, listed = original(facts, base, words, ask, tau, cap, check)
        recorded.append((facts, base, words, shown, listed, checks))
        return shown, listed

    def compare(memory, prompt, *, session_id, **kwargs):
        provider = memory.provider
        send = provider.transport
        extra = {}

        def widen(route, body, timeout):
            response = send(route, body, timeout)
            if route == "/judge" and body.get("k") and not body.get("scores_only"):
                unread = [r for r in response["facts"] if "strict" not in r]
                if unread:
                    request = {**body, "ids": [r["fact_id"] for r in unread], "k": 0, "scores_only": True}
                    scores = send(route, request, timeout)["facts"]
                    assert [s["fact_id"] for s in scores] == request["ids"]
                    extra.update({r["fact_id"]: r["strict"] for r in scores})
                    for r in unread:
                        r["strict"] = extra[r["fact_id"]]
            return response

        with patch.object(judged_recall, "decide", observe):
            baseline = recall(memory, prompt, session_id=session_id, **kwargs)
        with patch.object(provider, "transport", widen):
            other = recall(memory, prompt, session_id=session_id + "-wide", **kwargs)
        assert not other["degraded"] and other["stages"]["judge"] == baseline["stages"]["judge"] == "ran"
        expanded.append((extra, other["fact_ids"][:5]))
        return baseline

    with tempfile.TemporaryDirectory() as tmp:
        with patch.object(lme_ledger, "OUTPUT", Path(tmp)), patch.object(Memory, "recall", compare):
            lme_ledger.replay(items, models)
        runs = (Path(tmp) / "lme-ledger.jsonl").read_text(encoding="utf8").splitlines()

    for c, output, decision, (extra, wide) in zip(items, runs, recorded, expanded, strict=True):
        facts, base, words, shown, listed, checks = decision
        result = json.loads(output)
        assert c["qid"] == result["qid"]
        path = lme_ledger.DBROOT / (c["project"] + ".sqlite")
        by_text = {v: k for k, v in c["facts"].items()}
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            ids = {i: by_text[t] for i, t in db.execute("SELECT fact_id, content FROM facts")}
        rows = {f["fact_id"]: f for f in facts}
        for i, k in ids.items():
            if k.split("P")[0] != c["latest"]:
                continue
            f = rows.get(i, {})
            p = judged_recall.probability(f["strict"], i in words, f["rank"] == 0) if "strict" in f else None
            yield {
                "qid": c["qid"],
                "chunk": k,
                "base": i in base,
                "words": i in words,
                "rank": f.get("rank"),
                "strict": f.get("strict"),
                "p": round(p, 5) if p is not None else None,
                "addable": checks.get(i),
                "selected": i in shown,
                "listed": i in listed,
                "final": result["shown"],
                "extra_strict": extra.get(i),
                "wide": [ids[j] for j in wide],
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lme", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    frozen = (lme_ledger.OUTPUT / "lme-ledger.jsonl").read_text(encoding="utf8").splitlines()
    prior = {r["qid"]: r["shown"] for r in map(json.loads, frozen)}
    items = [
        c for c in cases(args.lme) if not c["abstain"] and c["latest"] not in {k.split("P")[0] for k in prior[c["qid"]]}
    ]
    assert len(items) == 11
    lme_ledger.build(items)
    results = list(trace(items, args.models.resolve()))
    assert all(r["final"] == prior[r["qid"]] for r in results)
    args.output.write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf8")
