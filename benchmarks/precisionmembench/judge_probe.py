"""The judge's raw reading of every (query, belief) pair of PrecisionMemBench's single-turn cases, for one Ledger mode.

    python benchmarks/precisionmembench/judge_probe.py <precisionmembench checkout> <out.json>

Same environment as ledger_service.py (LEDGER_PMB_MODE and the model paths). Seeds test-user's beliefs as the harness
does, then asks the sidecar's /judge for the strict logit, cosine and cosine rank of every stored belief per query.
Labels come from the case: relevant = the beliefs the case expects in relevantBeliefs; pinned beliefs are left out,
as the harness leaves them out of the search."""
import json
import sys
from pathlib import Path

import ledger_service
from agents_memory_ledger import client, sidecar
from agents_memory_ledger import config as settings


def text_of(b: dict) -> str:
    """The harness's beliefToText (canonical_name_aliases)."""
    return " ".join(p for p in [b["canonical_name"], *(b.get("aliases") or []), b["content"], b.get("why_it_matters")]
                    if p)


def main(checkout: str, out: str) -> None:
    root = Path(checkout) / "fixtures"
    beliefs = json.loads((root / "beliefs.seed.json").read_text("utf-8"))
    cases = json.loads((root / "retrieval.cases.json").read_text("utf-8"))
    stores = ledger_service.Stores()
    stores.reset()
    mine = [b for b in beliefs if b["user_id"] == "test-user"]
    for b in mine:
        stores.add("test-user", text_of(b), b["_id"])
    stores.wait()
    by_fact = stores.ids["test-user"]
    cfg = settings.load(ledger_service.ROOT / "test-user", {})
    url, store = sidecar.address(cfg), sidecar.store_id(cfg.file(cfg.values["storage"]["database"]))
    pinned = {b["_id"] for b in mine if b.get("pinned")}
    rows = []
    try:
        for case in cases:
            expect = case["expect"].get("relevantBeliefs", {})
            if case.get("userId") or not case["query"].strip() or (case.get("budget") or {}).get("maxBeliefs") == 0:
                continue
            relevant = set(expect.get("shouldOnlyInclude") or expect.get("mustInclude") or []) - pinned
            # the probe talks to the sidecar directly: a request to the service keeps it (and so the sidecar) from
            # its idle stop, which cut the slower 2B off after 60 seconds
            client.call(stores.running[1], "GET", "/v1/health", instance="probe")
            facts, ids = [], list(by_fact)
            for at in range(0, len(ids), 5):  # five at a time, as recall asks
                status, answer = sidecar.send(url, store, "/judge", {"query": case["query"], "ids": ids[at:at + 5],
                                                                     "k": 0, "min_trust": 0.0}, 120)
                assert status == 200, (status, answer)
                facts += answer["facts"]
            for f in facts:
                belief = by_fact[f["fact_id"]]
                if belief in pinned:
                    continue
                rows.append({"case": case["caseId"], "category": case["category"], "belief": belief,
                             "relevant": belief in relevant, "strict": f.get("strict"), "cos": f.get("cos"),
                             "rank": f.get("rank")})
    except Exception:
        stores._stop()  # the store and its sidecar.log stay for a look
        raise
    stores.reset()
    stores._stop()
    Path(out).write_text(json.dumps({"mode": ledger_service.MODE, "rows": rows}, indent=1), encoding="utf-8")
    print(f"{ledger_service.MODE}: {len(rows)} pairs, {sum(r['relevant'] for r in rows)} relevant")


if __name__ == "__main__":
    assert text_of({"canonical_name": "a", "aliases": ["b"], "content": "c", "why_it_matters": None}) == "a b c"
    main(*sys.argv[1:3])
