"""The probe of P7: 24 made-up messages of pasted text over one small bank of a spent exam. A direction only, never trained on.
    python probe.py set <bank.json> <written.jsonl> <labelled.jsonl, or -> <out folder>             -> p7set.json, plan-p7.json, and blind.jsonl for the labeller (texts alone, in another order)
    python probe.py tell <folder of pick_hard.py> <out folder> <text> <threshold> <least logit>        what main, the sentence and the passage give, after record.py and passages.py have read the set
A fact is needed where the writer and the labeller both say so; where only one of them does, or the labeller was unsure, it counts for neither side."""
import json, random, sys
from pathlib import Path


def lines(p): return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def made(bank, written, labelled, out):
    facts, w, out = json.loads(Path(bank).read_text(encoding="utf-8")), lines(written), Path(out); told = {r["id"]: r for r in lines(labelled)} if labelled != "-" else {}; ms = []
    for m in w:
        assert 400 <= len(m["text"]) <= 900 and m["text"].count(m["name"]) == 1 and set(m["right"]) | set(m["near"]) <= set(facts) and bool(m["right"]) == m["needs"], m["id"]
        a, b, c = set(m["right"]), *((set(told[m["id"]][k]) for k in ("right", "unsure")) if told else (set(m["right"]), set())); ms.append(dict(id=m["id"], group=m["id"], text=m["text"], before="", kind=m["kind"], labels={f: "yes" if f in a & b else "unsure" if f in a | b | c else "no" for f in facts}, right=sorted(a & b), own=m["near"], doubt=[], chain=[]))
    assert len(ms) == 24 and sum(m["needs"] for m in w) == 12; blind = [dict(id=m["id"], text=m["text"]) for m in w]; random.Random(7).shuffle(blind); (out / "blind.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in blind), encoding="utf-8", newline="\n")
    (out / "p7set.json").write_text(json.dumps({"P7": [dict(store="P7", facts=facts, messages=ms)]}, ensure_ascii=False), encoding="utf-8", newline="\n"); (out / "plan-p7.json").write_text(json.dumps(dict(root="rec", sets=dict(P7=dict(kind="old", path="p7set.json", name="P7", records=["P7"])))))
    print(len(ms), "messages, characters", min(len(m["text"]) for m in ms), "to", max(len(m["text"]) for m in ms), "| needed by both:", sum(bool(m["right"]) for m in ms), "messages,", sum(len(m["right"]) for m in ms), "facts | one of them alone says so, or the labeller was unsure:", sum(v == "unsure" for m in ms for v in m["labels"].values()))


def told(folder, out, k, cut, least):
    sys.argv[1] = folder; import choose as c  # it finds pick_hard.py by its first argument
    out, cut, least = Path(out), float(cut), float(least); rec = {r["id"]: r for r in lines(out / "rec/e0/P7.jsonl")}; found = {r["id"]: r["found"] for r in lines(out / "found.jsonl")}; ms = json.loads((out / "p7set.json").read_text(encoding="utf-8"))["P7"][0]["messages"]; n = {}
    for m in ms:
        r = rec[m["id"]]; best = max((x[6] for x in r["reads"] if x[0] == "whole"), default=0.); main = list(r["given"]); print(m["id"], m["kind"], "needs", m["right"], "| main", main, end="")
        for name in ("main", "sentence", k):
            got = main + ([x["fact"] for x in found.get(m["id"], []) if x["fact"] not in main and c.adds(x, name, cut, least, best)][:c.CAP - len(main)] if name != "main" else []); right, wrong = sum(f in m["right"] for f in got), sum(m["labels"][f] == "no" for f in got); s = n.setdefault((name, bool(m["right"])), [0] * 5); s[0] += 1; s[1] += right > 0; s[2] += wrong > 0; s[3] += right; s[4] += wrong
        print(" |", "; ".join(f"{x['fact']}{'*' if x['fact'] in m['right'] else ''} '{x['word']}' sentence {x['reads']['sentence'][4]:+.1f} passage {x['reads'][k][4]:+.1f}" for x in found.get(m["id"], [])))
    for (name, needs), s in n.items(): print(f"{name:9s} {'needs a fact' if needs else 'needs none  '}: {s[0]} messages, with a needed one given {s[1]}, with an unneeded one given {s[2]}; facts right {s[3]}, wrong {s[4]}")


if __name__ == "__main__": dict(set=made, tell=told)[sys.argv[1]](*sys.argv[2:])
