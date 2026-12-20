"""How far word overlap alone separates relevant from other (query, fact) pairs, per data source. Counts only: no
sentence is printed. A high AUC means a judge trained on that source can score by overlap and still look right.

    python overlap_auc.py <precisionmembench checkout> <PMB probe.json> <R-A1.json> [<R-A2 dir>]

Tokens: CJK character bigrams, and Latin words of 3+ letters outside a small stop list, cut to 5 letters (a crude
stem). Feature: the share of the query's tokens found in the fact text."""
import json
import re
import sys
from pathlib import Path

STOP = set("""the and for with from that this are was were been have has had what which who whom how when where why can
could should would will may might must not any all some more most other such than too very just also only own same
there here about into over under your you our they them their its it's please tell show give find know think want need
make get use using used let""".split())


def tokens(text):
    text = text.lower()
    out = {w[:5] for w in re.findall(r"[a-z0-9]{3,}", text) if w not in STOP}
    for run in re.findall(r"[一-鿿]+", text):
        out |= {run[i:i + 2] for i in range(len(run) - 1)} or {run}
    return out


def feature(query, fact):
    q = tokens(query)
    return len(q & tokens(fact)) / len(q) if q else 0.0


def auc(pos, neg):
    """Mann-Whitney AUC with ties counted half, by ranks (pos and neg are lists of floats)."""
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank, i, total = 0.0, 0, 0.0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        mid = (i + j + 1) / 2
        total += mid * sum(1 for k in range(i, j) if allv[k][1])
        i = j
    return (total - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def report(name, pairs):
    docs = {f for _, f, _ in pairs}
    df = {}
    for f in docs:
        for t in tokens(f):
            df[t] = df.get(t, 0) + 1
    rare = {t for t, n in df.items() if n <= max(1, 0.05 * len(docs))}  # a token in at most 5% of the source's facts
    feat = lambda q, f: len(tokens(q) & tokens(f) & rare) / max(1, len(tokens(q)))
    pos = [feat(q, f) for q, f, y in pairs if y]
    neg = [feat(q, f) for q, f, y in pairs if not y]
    print(f"{name:<34} pairs {len(pairs):>6} pos {len(pos):>5}  AUC {auc(pos, neg):.3f}  "
          f"pos with no overlap {sum(v == 0 for v in pos) / len(pos):.0%}  neg with overlap {sum(v > 0 for v in neg) / len(neg):.0%}")


def lines(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def ledger_set(data, with_keywords):
    pairs = []
    for ws in data["workspaces"]:
        for q in ws["queries"]:
            yes = set(q["yes"])
            for f in ws["facts"]:
                text = f["content"] + (" " + f["title"] + " " + " ".join(f["keywords"]) if with_keywords else "")
                pairs.append((q["text"], text, f["id"] in yes))
    return pairs


def main(pmb, probe, ra1, ra2=None):
    root = Path(__file__).resolve()
    repo = Path("training/recall")
    b2 = lines(repo / "scenario-v1/b2/pairs.jsonl")
    report("B2 scenario train, doc+keywords", [(r["q"], r["doc"], r["y"]) for r in b2 if r["split"] == "train"])
    report("B2 scenario train, content only", [(r["q"], r["doc"].split("\nKeywords:")[0], r["y"]) for r in b2
                                               if r["split"] == "train"])
    v2 = lines(repo / "task-v2/reviewed/rows.jsonl")
    report("task-v2 train (no keywords)", [(r[lab], r["fact"], lab == "yes") for r in v2 if r["split"] == "train"
                                           for lab in ("yes", "no")])
    beliefs = {b["_id"]: b for b in json.loads((Path(pmb) / "fixtures/beliefs.seed.json").read_text("utf-8"))}
    cases = {c["caseId"]: c["query"] for c in json.loads((Path(pmb) / "fixtures/retrieval.cases.json").read_text("utf-8"))}
    text = lambda b: " ".join(p for p in [b["canonical_name"], *(b.get("aliases") or []), b["content"],
                                          b.get("why_it_matters")] if p)
    rows = json.loads(Path(probe).read_text("utf-8"))["rows"]
    report("PrecisionMemBench (probe pairs)", [(cases[r["case"]], text(beliefs[r["belief"]]), r["relevant"]) for r in rows])
    data = json.loads(Path(ra1).read_text("utf-8"))
    report("R-A1 content+title+keywords", ledger_set(data, True))
    report("R-A1 content only", ledger_set(data, False))
    if ra2:
        data = json.loads(Path(ra2).read_text("utf-8"))
        report("R-A2 content+title+keywords", ledger_set(data, True))
        report("R-A2 content only", ledger_set(data, False))


if __name__ == "__main__":
    main(*sys.argv[1:])
