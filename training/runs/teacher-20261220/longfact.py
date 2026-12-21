"""Does the adapter read long facts worse than the base does? Counts only, never text. Run from the repo root.

  longfact.py make    work/longfact-pairs.json: the long-fact pilot (gpt-3.jsonl) and the same writer's first 100
                      short-fact groups as sealed, one {id, q, doc} per pair, shuffled, no labels
  longfact.py score   work/longfact-scores.json {"<model>": {"<id>": raw logit}} against the labels, short and long
  longfact.py cut     work/longclause-pairs.json: every long fact cut at sentence punctuation, each piece and each
                      two neighbouring pieces paired with the same question, no labels
  longfact.py pieces  work/longclause-scores.json (same shape): a fact scored as its best piece, against the
                      whole fact read at once

The long labels are the writer's own and unreviewed; the short ones went through the 12-18 cross-check.
"""
import json
import math
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEW = HERE.parents[1] / "recall/new-20261218"
CUT = math.log(.10 / .90)  # the shipped adapter's push threshold (INT8, 0.10) as a logit: approximate on BF16 scores


def pairs():
    """{id: (question, fact, label)}; ids are <short|long>/<group>/<field>."""
    out = {}
    for line in (NEW / "sealed/pairs.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if re.search(r"/G(0\d\d|100)/", r["key"]):
            out["short/" + r["key"].split("/", 1)[1]] = (r["q"], r["doc"], r["y"])
    for line in (NEW / "gpt-3.jsonl").read_text(encoding="utf-8-sig").splitlines():
        r = json.loads(line)
        for field, q, doc, y in ((("bridge", "yes", "bridge", 1), ("fact", "yes", "fact", 1), ("other", "yes", "other", 0))
                                 if r["kind"] == "twohop" else (("yes", "yes", "fact", 1), ("no", "no", "fact", 0))):
            out[f"long/{r['id']}/{field}"] = (r[q], r[doc], y)
    return out


def auroc(yes, no):
    return sum((a > b) + (a == b) / 2 for a in yes for b in no) / (len(yes) * len(no))


def score():
    labelled = pairs()
    for model, scores in json.loads((HERE / "work/longfact-scores.json").read_text(encoding="utf-8")).items():
        for part in ("short", "long"):
            got = {k: (scores[k], y) for k, (_, _, y) in labelled.items() if k.startswith(part)}
            yes, no = ([s for s, y in got.values() if y == want] for want in (1, 0))
            groups = {k.rsplit("/", 1)[0] for k in got}
            side = lambda g, good: [got[k][0] for k in got if k.startswith(g + "/") and got[k][1] == good]
            ordered = sum(min(side(g, 1)) > max(side(g, 0)) for g in groups if side(g, 1) and side(g, 0))
            print(model, part, f"AUROC {auroc(yes, no):.4f}", "| groups with every YES above every NO", ordered, "of",
                  sum(bool(side(g, 1) and side(g, 0)) for g in groups), "| at 0.10: YES shown", sum(s >= CUT for s in yes),
                  "of", len(yes), "NO shown", sum(s >= CUT for s in no), "of", len(no))


OPEN, CLOSE = "“「『（(【[《", "”」』）)】]》"  # not ‘ ’: the second is also the English apostrophe
ABBREVIATION = re.compile(r"(?:\b(?:e\.g|i\.e|etc|vs|mr|mrs|ms|dr|no|st|approx)|\b[A-Za-z]|\d)\.$", re.I)


def split(doc, marks):
    """*doc* cut after each of *marks* that stands outside quotes and brackets, and nowhere else: a quotation that
    ends its own sentence stays with what follows it, because a rule cannot tell whether the outer sentence goes on.
    A run of marks cuts once; '.' and ',' cut only before a space, and '.' not after an abbreviation, an initial or
    a number. Never at a colon or an enumeration comma."""
    out, start, depth, straight = [], 0, 0, False
    for i, ch in enumerate(doc):
        after = doc[i + 1:i + 2]
        depth += (ch in OPEN) - (ch in CLOSE and depth > 0)
        straight ^= ch == '"'
        if depth or straight or after in marks + CLOSE + '"':
            continue
        if ch in ".," and (after.strip() or (ch == "." and ABBREVIATION.search(doc[start:i + 1]))):
            continue
        if ch in marks:
            out.append(doc[start:i + 1].strip())
            start = i + 1
    return [p for p in out + [doc[start:].strip()] if p]


def joined(parts, least, question=False):
    """Pieces under *least* characters join a neighbour; with *question*, one ending in a question joins its answer."""
    out = []
    for p in parts:
        short = out and (len(out[-1]) < least or len(p) < least or (question and out[-1][-1] in "？?"))
        out = out[:-1] + [out[-1] + (" " if out[-1][-1].isascii() else "") + p] if short else out + [p]
    return out


def cut(doc):
    """{piece id: text}. c<n> a sentence, w<n> sentences n and n+1, h<n> the first sentence put before sentence n
    (it names what the rest is about), k<n> a clause cut at commas too."""
    parts = joined(split(doc, "。！？!?；;."), 8, question=True)
    clauses = [c for p in parts for c in joined(split(p, "，,"), 40 if p.isascii() else 15)]
    return {**{f"c{n}": p for n, p in enumerate(parts)},
            **{f"w{n}": parts[n] + " " + parts[n + 1] for n in range(len(parts) - 1)},
            **{f"h{n}": parts[0] + " " + parts[n] for n in range(1, len(parts))},
            **{f"k{n}": c for n, c in enumerate(clauses)}}


def selftest():
    s = lambda d: split(d, "。！？!?；;.")
    assert s("他说：“周五前交。别拖！”然后走了。第二句。") == ["他说：“周五前交。别拖！”然后走了。", "第二句。"]
    assert s("经理的原话是“不行。”财务照办。下周再议。") == ["经理的原话是“不行。”财务照办。", "下周再议。"]
    assert s("规则如下：一、先登记；二、再领用。") == ["规则如下：一、先登记；", "二、再领用。"]
    assert s("能退吗？！能，七天内。") == ["能退吗？！", "能，七天内。"]
    assert s("Dr. Lee set it at 3.5 mg, e.g. for adults. Ask first (see note. Page 2). Done.") == \
        ["Dr. Lee set it at 3.5 mg, e.g. for adults.", "Ask first (see note. Page 2).", "Done."]
    assert s('She said "wait. Not yet." Then left. He stayed.') == ['She said "wait. Not yet." Then left.', "He stayed."]
    assert joined(s("能退吗？能，七天内都可以退。超过七天就不能退了。好。"), 8, question=True) ==         ["能退吗？能，七天内都可以退。", "超过七天就不能退了。好。"]
    assert split("押金三百元，退房时（如无损坏，当场）退还，周末除外", "，,") == ["押金三百元，", "退房时（如无损坏，当场）退还，", "周末除外"]
    assert split("Bring 1,200 yuan, the red folder, and a pen", "，,") == ["Bring 1,200 yuan,", "the red folder,", "and a pen"]
    print("selftest passed")


def pieces():
    labelled = {k: v for k, v in pairs().items() if k.startswith("long")}
    kinds = {json.loads(line)["id"]: json.loads(line)["kind"]
             for line in (NEW / "gpt-3.jsonl").read_text(encoding="utf-8-sig").splitlines()}
    whole, cuts = (json.loads((HERE / f"work/{name}-scores.json").read_text(encoding="utf-8")) for name in ("longfact", "longclause"))
    for model in cuts:
        best = lambda k, way: max(cuts[model][f"{k}#{p}"] for p in cut(labelled[k][1]) if p[0] in way)
        entire = lambda k: cuts[model].get(k, whole[model][k])  # scored on the same machine as the pieces when it is there
        ways = {"whole fact": entire, "best sentence": lambda k: best(k, "c"),
                "best sentence or two neighbours": lambda k: best(k, "cw"),
                "best sentence, the first one put before it": lambda k: max(cuts[model][f"{k}#c0"], best(k, "h") if
                                                                         any(p[0] == "h" for p in cut(labelled[k][1])) else -math.inf),
                "best clause, cut at commas too": lambda k: best(k, "k"),
                "whole fact or its best sentence": lambda k: max(entire(k), best(k, "c"))}
        for name, read in ways.items():
            for part in ("all", "plain", "twohop"):
                got = [(read(k), y) for k, (_, _, y) in labelled.items() if part in ("all", kinds[k.split("/")[1]])]
                yes, no = ([s for s, y in got if y == want] for want in (1, 0))
                print(model, "|", name, "|", part, f"| AUROC {auroc(yes, no):.4f} | at 0.10: YES shown", sum(s >= CUT for s in yes),
                      "of", len(yes), "NO shown", sum(s >= CUT for s in no), "of", len(no))


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score()
    elif sys.argv[1] in ("pieces", "selftest"):
        {"pieces": pieces, "selftest": selftest}[sys.argv[1]]()
    elif sys.argv[1] == "cut":
        batch = [dict(id=f"{k}#{p}", q=q, doc=text) for k, (q, doc, _) in pairs().items() if k.startswith("long")
                 for p, text in cut(doc).items()]
        random.Random(0).shuffle(batch)
        (HERE / "work/longclause-pairs.json").write_text(json.dumps(batch, ensure_ascii=False, indent=1), encoding="utf-8")
        per = [sum(p[0] == "c" for p in cut(doc)) for k, (_, doc, _) in pairs().items() if k.startswith("long")]
        print(len(batch), "pairs; sentences per fact min/median/max", min(per), sorted(per)[len(per) // 2], max(per),
              "| piece characters median", sorted(len(b["doc"]) for b in batch)[len(batch) // 2])
    else:
        batch = [dict(id=k, q=q, doc=doc) for k, (q, doc, _) in pairs().items()]
        random.Random(0).shuffle(batch)
        (HERE / "work/longfact-pairs.json").write_text(json.dumps(batch, ensure_ascii=False, indent=1), encoding="utf-8")
        print(len(batch), "pairs:", {p: sum(k.startswith(p) for k in pairs()) for p in ("short", "long")})
