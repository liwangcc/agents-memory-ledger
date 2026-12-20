"""Do the judges lean on word overlap? PrecisionMemBench probe pairs split by whether the query shares a content word
with the belief text, per judge: median raw logit and how many clear the gate's 1.44 bar (no words, not closest).

    python overlap_probe.py <precisionmembench checkout> <probe.json>..."""
import json
import re
import statistics
import sys
from pathlib import Path

STOP = set("""a an the and or but if then so to of in on at by for with from into over under about as is are was were be
been being do does did have has had i me my we our you your it its this that these those what which who whom how when
where why can could should would will shall may might must not no yes any all some more most other such than too very
just also only own same there here up down out off again further once let make get use using used want need please
tell show give find know think""".split())


def words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 2}


def stem(ws):
    return {w[:5] for w in ws}  # shortcut: 5-letter prefix as a crude stem, enough to catch plural/verb forms


def main(checkout, *probes):
    root = Path(checkout) / "fixtures"
    beliefs = {b["_id"]: b for b in json.loads((root / "beliefs.seed.json").read_text("utf-8"))}
    cases = {c["id"] if "id" in c else c["caseId"]: c for c in json.loads((root / "retrieval.cases.json").read_text("utf-8"))}
    text = lambda b: " ".join(p for p in [b["canonical_name"], *(b.get("aliases") or []), b["content"],
                                          b.get("why_it_matters")] if p)
    for path in probes:
        data = json.loads(Path(path).read_text("utf-8"))
        groups = {True: [], False: []}
        negs = {True: [], False: []}
        for r in data["rows"]:
            if r["strict"] is None:
                continue
            q = cases[r["case"]]["query"]
            shared = bool(stem(words(q)) & stem(words(text(beliefs[r["belief"]]))))
            (groups if r["relevant"] else negs)[shared].append(r["strict"])
        line = [data["mode"]]
        for shared in (True, False):
            pos, neg = groups[shared], negs[shared]
            line.append(f"{'overlap' if shared else 'no overlap'}: relevant n={len(pos)} median {statistics.median(pos):+.2f}"
                        f" >=1.44 {sum(s >= 1.44 for s in pos)} >=-2 {sum(s >= -2 for s in pos)}"
                        f" | others n={len(neg)} median {statistics.median(neg):+.2f} >=1.44 {sum(s >= 1.44 for s in neg)}")
        print("\n  ".join(line))


if __name__ == "__main__":
    main(*sys.argv[1:])
