"""Check exact cached reader requests and compare unrestricted vs admission-checked first pointers."""
import calendar
import csv
import re
import json
import sys
from collections import Counter
from pathlib import Path

from full_report import benchmark_f1, qa_data
from locomo_local import prepare
from shared_reader import source, locomo_jobs, key, MODEL
from locomo_reader import score
from calendar_probe import DATE, YEAR
from agents_memory_ledger.engine.semantic import judged_recall as rule


def check_month(text, body):
    spans = list(DATE.finditer(text))
    if len(spans) != 1:
        return False
    span = spans[0][0]
    year = re.search(YEAR, span)
    month = calendar.month_name[int(body[5:7])]
    return bool(re.search(rf"\b{month}\b", span, re.I) and (not year or year[0] == body[:4]))

out = Path(__file__).parent
data = source(sys.argv[1])
work = Path(sys.argv[2])
base = qa_data(locomo_jobs(data, ["ledger"]))
root = Path("results/full-local")
raw = json.loads((root / "pointer-first.json").read_bytes())
assert raw["model"] == MODEL
pointers = {r["qid"]: r for r in raw["rows"]}
assert len(pointers) == len(raw["rows"]) == 375
with (root / "queries.csv").open(encoding="utf-8-sig", newline="") as f:
    records = {(int(r["index"]), r["qid"]): r for r in csv.DictReader(f)
               if r["task"] == "locomo" and r["mode"] == "ledger"}

events = []
exact = {(r["index"], r["qid"]):r for r in json.loads((out/"empty-check.json").read_bytes())}
assert len(exact) == 64
totals = {k: Counter() for k in ["original", "first", "checked", "checked_date", "same_month", "date_only"]}
for i, sample in enumerate(data):
    fixture = prepare(sample)
    facts = {f["id"]: f["content"] for f in fixture["facts"]}
    inputs = json.loads((work / f"inputs-{i}.json").read_bytes())
    dates = json.loads((work / f"dates-{i}.json").read_bytes())
    for q, row in zip(fixture["queries"], inputs, strict=True):
        j = q["id"]
        assert row["qid"] == j
        r = records.pop((i, j))
        before = base[f"locomo-{i}-ledger", j]
        adv = q["category"] == 5
        ev = set(q["gold"])
        assert ev == set(r["gold"].split())
        initial = r["shown"].split()
        added = r["pointers"].split()[:1] if not initial else []
        assert not added or not r["extra"]
        eligible = date_allowed = same_month = date_only = False
        if added:
            ref = added[0]
            after = pointers[f"{i}:{j}"]
            prompt = f"Notes:\n{facts[ref]}\nQuestion: {q['text']}"
            assert after["key"] == key(prompt) and after["finish"] == "stop"
            assert before["abstain"] and after["abstain"] == (after["answer"].strip().upper().rstrip(".!") == "UNKNOWN")
            doc = next(d for d in row["docs"] if d[0] == ref)
            assert row["ask"] and (doc[1] < 5 or ref in row["base"])
            eligible = bool(doc[4])
            date_allowed = ref in dates.get(j, [])
            trace = exact.pop((i,j))
            assert trace["ref"] == ref and trace["reproduced"]
            same_month = date_allowed and check_month(q["text"], facts[ref])
            date_only = same_month and trace["p"] >= rule.ADD
            events.append(dict(index=i, qid=j, cat=q["category"], ref=ref, hit=ref in ev,
                               date_only=date_only,
                               date_allowed=date_allowed, same_month=same_month,
                               checked=eligible, base=ref in row["base"], answered=not after["abstain"],
                               delta=after.get("f1", 0)-before.get("f1", 0)))
        for mode, c in totals.items():
            change = bool(added) and (mode == "first" or (mode in {"checked","checked_date","same_month"} and eligible) or
                                      (mode == "checked_date" and date_allowed) or
                                      (mode == "same_month" and same_month) or (mode == "date_only" and date_only))
            shown = added if change else initial
            answer = after if change else before
            if adv:
                c.update(adversarial=1, adv_nonempty=int(bool(shown)), adv_refused=int(answer["abstain"]))
            else:
                gold = sample["qa"][int(j)]["answer"]
                assert score(answer["answer"], gold) == answer["f1"]
                c.update(answerable=1, f1=answer["f1"], refused=int(answer["abstain"]),
                         upstream=benchmark_f1(answer["answer"], str(gold), q["category"]))
                if ev:
                    c.update(valid=1, hits=int(bool(ev.intersection(shown))), complete=int(ev <= set(shown)),
                             n=len(shown), matched=len(ev.intersection(shown)))
assert not records and not exact and len(events) == 64
for mode, c in totals.items():
    assert (c["answerable"], c["valid"], c["adversarial"]) == (1540, 1527, 446)
    c.update(precision=100*c["matched"]/c["n"])
    for k in ("f1", "upstream"):
        c[k] *= 100/c["answerable"]
    print(mode, dict(c))
(out / "reader.json").write_text(json.dumps(dict(totals=totals, changed=events), indent=1)+"\n", encoding="utf8")
