"""A user's message with more in it than the question: is the fact still given, and does cutting the message at its
punctuation and judging each piece bring it back? Counts only, never text. Run from the repo root.

  promptsplit.py make    work/promptsplit-pairs.json: every writer's question of gpt.jsonl (short facts) and
                         gpt-3.jsonl (long facts) as written, with a short remark after a comma ("…, can you recall
                         that"), and with another request after a full stop; then each piece of the two longer
                         messages, cut at sentence ends and at commas. Each against its own fact (the writer's YES and
                         NO) and three other facts of the same file (nothing to do with it). No labels in the file.
  promptsplit.py score   work/promptsplit-scores.json {"e2": {id: raw logit}} -> what passes the shipped threshold

The remarks and requests are mine and say nothing a stored fact would answer. shortcut: three random facts stand in
for the rest of a store; run it on a real pool before this becomes a product rule.
"""
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from longfact import CUT, HERE, NEW, joined, split

REMARK = {"zh": ["这样能召回吗", "你还记得吗", "帮我看一下", "之前跟你说过的", "先别急着回答"],
          "en": ["can you recall that", "do you still remember", "take a look for me", "I told you about it before"]}
REQUEST = {"zh": ["另外把今天的待办按轻重缓急排一下。", "顺便帮我想三个周末带孩子出门的去处。", "回头再提醒我给车子续保险。"],
           "en": ["Also sort today's to-do list by urgency.", "And suggest three places for a weekend trip.",
                  "Remind me later to renew the car insurance."]}


def pieces(message):
    """(sentences, comma-level clauses) of a message; a piece under four characters joins its neighbour."""
    sentences = joined(split(message, "。！？!?；;."), 4)
    return sentences, [c for s in sentences for c in joined(split(s, "，,"), 4)]


def cases():
    """[(id, label, fact, {variant: [message, ...]})]: 'asked' the question, 'remark' and 'request' the longer ones."""
    out = []
    for name in ("gpt", "gpt-3"):
        rows = [json.loads(l) for l in (NEW / f"{name}.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()]
        rows = [r for r in rows if r["kind"] != "twohop"]
        for r in rows:
            rng = random.Random(r["id"])
            others = [o["fact"] for o in rng.sample([o for o in rows if o["id"] != r["id"]], 3)]
            for side, label in (("yes", 1), ("no", 0)):
                q = r[side].strip()
                lang = "zh" if re.search("[一-鿿]", q) else "en"
                bare = q.rstrip("。.？?！! ")
                remark = bare + ("，" if lang == "zh" else ", ") + rng.choice(REMARK[lang])
                request = q + ("" if q[-1] in "。.？?！!" else ("。" if lang == "zh" else ".")) + (" " if lang == "en" else "") + rng.choice(REQUEST[lang])
                variants = {"asked": [q], "remark": [remark], "request": [request],
                            "remark cut at commas": pieces(remark)[1], "request cut at sentences": pieces(request)[0],
                            "request cut at commas": pieces(request)[1]}
                out.append((f"{name}/{r['id']}/{side}/own", label, r["fact"], variants))
                out += [(f"{name}/{r['id']}/{side}/other{n}", 0, fact, variants) for n, fact in enumerate(others)]
    return out


def key(message, fact):
    return hashlib.sha256((message + "\0" + fact).encode("utf-8")).hexdigest()[:16]


def make():
    pairs = {}
    for _, _, fact, variants in cases():
        for messages in variants.values():
            for m in messages:
                pairs[key(m, fact)] = dict(id=key(m, fact), q=m, doc=fact)
    (HERE / "work/promptsplit-pairs.json").write_text(json.dumps(list(pairs.values()), ensure_ascii=False), encoding="utf-8")
    n = [len(v["request cut at commas"]) for _, _, _, v in cases()]
    print(len(pairs), "pairs for", len(cases()), "cases; pieces of the longest message: median", sorted(n)[len(n) // 2], "max", max(n))


def score():
    scores = json.loads((HERE / "work/promptsplit-scores.json").read_text(encoding="utf-8"))["e2"]
    table = {}
    for cid, label, fact, variants in cases():
        source, _, _, which = cid.split("/")
        group = ("short facts" if source == "gpt" else "long facts", "should give" if label else
                 "writer's NO" if which == "own" else "unrelated fact")
        best = {name: max(scores[key(m, fact)] for m in messages) for name, messages in variants.items()}
        best["remark, whole or cut"] = max(best["remark"], best["remark cut at commas"])
        best["request, whole or cut"] = max(best["request"], best["request cut at commas"])
        row = table.setdefault(group, dict(n=0))
        row["n"] += 1
        for name, value in best.items():
            row[name] = row.get(name, 0) + (value >= CUT)
    for group, row in sorted(table.items()):
        print(group, row)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    {"make": make, "score": score}[sys.argv[1]]()
