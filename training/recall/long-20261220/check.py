"""Long-conversation stores against WRITER.md: format, counts and the mechanical promises. Prints ids, never text.

    python training/recall/long-20261220/check.py [folder]   every file in pilot/, or in the folder named
                                                             (any other folder also gets the second-round checks)
    python training/recall/long-20261220/check.py selftest
"""
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUOTA = {"single": 18, "time": 10, "multi": 8, "infer": 5, "update": 5, "none": 4}
TURN = {"id", "date", "speaker", "text"}
ASKED = {"id", "type", "question", "answer", "evidence", "near"}


def grams(text):
    """English words and Chinese character pairs: what two texts can share on the surface."""
    text = text.lower()
    out = set(re.findall(r"[a-z][a-z0-9'-]{2,}", text))
    for run in re.findall(r"[一-鿿]+", text):
        out |= {run[i:i + 2] for i in range(len(run) - 1)}
    return out


def size(text, lang):
    return len(re.sub(r"\s", "", text)) if lang == "zh" else len(text.split())


def hard(store):
    """Second round: the evidence must not stand out from the turns that compete with it."""
    turns = {t["id"]: t for t in store["turns"]}
    words = {i: grams(t["text"] + " " + t.get("note", "")) for i, t in turns.items()}
    asked = [q for q in store["questions"] if q["evidence"]]
    proof = {i for q in asked for i in q["evidence"]}
    near = {i for q in store["questions"] for i in q["near"]} - proof
    bad = [f"near {q['id']}" for q in store["questions"] if not 4 <= len(q["near"]) <= 6]
    if sum("note" in turns[i] for i in near) < .9 * len(near):
        bad.append("under nine in ten near turns carry a note")
    mean = lambda ids: sum(len(turns[i]["text"]) for i in ids) / max(1, len(ids))
    if mean(proof) > 1.15 * mean(near):
        bad.append(f"evidence turns average {mean(proof):.0f} characters, near turns {mean(near):.0f}")
    top = sum(max(turns, key=lambda i: (len(grams(q["question"]) & words[i]), i)) in q["evidence"] for q in asked)
    if top > .45 * len(asked):
        bad.append(f"word overlap alone finds the evidence in {top} of {len(asked)} questions")
    return bad


def check(store, name, second=False):
    """Every way *store* breaks the spec, as short strings that name ids only."""
    bad = []
    lang, kind, people = store.get("lang"), store.get("kind"), store.get("people") or []
    if store.get("id") != name or f"{lang}-{kind}" != name.rsplit("-", 1)[0] or kind not in ("chat", "assistant"):
        bad.append("id, lang or kind does not match the file name")
    if len(set(people)) != 2 or (kind == "assistant") != (people[1:] == ["Assistant"]):
        bad.append("people")
    turns, sessions = store.get("turns") or [], {}
    for t in turns:
        if not TURN <= set(t) <= TURN | {"note"} or not re.fullmatch(r"S\d\d:\d\d", str(t.get("id"))):
            bad.append(f"turn fields {t.get('id')}")
            continue
        sessions.setdefault(t["id"][:3], []).append(t)
        low, high = (8, 160) if lang == "zh" else (5, 80)
        if not low <= size(t["text"], lang) <= high:
            bad.append(f"turn length {t['id']}")
        if len(f"{t['date']} {t['speaker']}: {t['text']} {t.get('note', '')}") > 500:  # all one fact holds in the service
            bad.append(f"record length {t['id']}")
        if "note" in t and not 0 < size(t["note"], lang) <= (40 if lang == "zh" else 25):
            bad.append(f"note length {t['id']}")
        if t["speaker"] not in people:
            bad.append(f"speaker {t['id']}")
        if lang == "zh" and not re.search("[一-鿿]", t["text"]):
            bad.append(f"not Chinese {t['id']}")
    ids = [t["id"] for ts in sessions.values() for t in ts]
    want = [f"S{s:02d}:{n:02d}" for s, ts in enumerate(sessions.values(), 1) for n in range(1, len(ts) + 1)]
    if ids != want:
        bad.append("turn ids are not S01:01 onward without gaps")
    if not (14 <= len(sessions) <= 20 and 300 <= len(ids) <= 400):
        bad.append(f"{len(sessions)} sessions, {len(ids)} turns")
    try:
        days = [date.fromisoformat(ts[0]["date"]) for ts in sessions.values()]
        if days != sorted(days) or not 120 <= (days[-1] - days[0]).days <= 310:
            bad.append("session dates go backwards or span under 4 or over 10 months")
    except (ValueError, TypeError, IndexError):
        bad.append("dates are not YYYY-MM-DD")
    bad += [f"session {s}: {len(ts)} turns or mixed dates" for s, ts in sessions.items()
            if not 12 <= len(ts) <= 30 or len({t["date"] for t in ts}) != 1]
    noted = sum("note" in t for t in turns)
    if not len(ids) / 5 <= noted <= len(ids) / 2:
        bad.append(f"{noted} notes for {len(ids)} turns")
    questions, known, used = store.get("questions") or [], set(ids), set()
    if [q.get("id") for q in questions] != [f"q{n:02d}" for n in range(1, 51)]:
        bad.append("question ids are not q01 to q50")
    if Counter(q.get("type") for q in questions) != QUOTA:
        bad.append("question type counts")
    for q in questions:
        kind_ = q.get("type")
        if not ASKED <= set(q) <= ASKED | ({"stale"} if kind_ == "update" else set()):
            bad.append(f"question fields {q.get('id')}")
            continue
        proof, near, stale = q["evidence"], q["near"], q.get("stale", [])
        every = proof + near + stale
        if len(set(every)) != len(every) or not set(every) <= known:
            bad.append(f"repeated or unknown turn {q['id']}")
        if not second and not 2 <= len(near) <= 5:
            bad.append(f"near {q['id']}")
        spread = len({t[:3] for t in proof})
        if {"none": proof or q["answer"] != "unknown", "multi": not 2 <= len(proof) <= 4 or spread < 2,
            "update": not proof or not stale}.get(kind_, not proof):
            bad.append(f"evidence {q['id']}")
        used |= {t[:3] for t in proof}
    if len(used) < 12:
        bad.append(f"evidence sits in {len(used)} sessions")
    return bad + (hard(store) if second and not bad else [])


def selftest():
    turns = [dict(id=f"S{s:02d}:{n:02d}", date=f"2025-{1 + s // 3:02d}-{1 + s:02d}", speaker=("Ann", "Bo")[n % 2],
                  text="one two three four five six", **({"note": "Ann said it"} if n % 3 == 0 else {}))
             for s in range(1, 16) for n in range(1, 22)]
    kinds = [k for k, n in QUOTA.items() for _ in range(n)]
    asked = []
    for i, k in enumerate(kinds):
        s = 1 + i % 13
        proof = {"none": [], "multi": [f"S{s:02d}:01", f"S{s + 1:02d}:01"]}.get(k, [f"S{s:02d}:01"])
        asked.append(dict(id=f"q{i + 1:02d}", type=k, question="q", answer="unknown" if k == "none" else "a",
                          evidence=proof, near=[f"S{s:02d}:05", f"S{s:02d}:06"],
                          **({"stale": [f"S{s:02d}:07"]} if k == "update" else {})))
    store = dict(id="en-chat-01", lang="en", kind="chat", people=["Ann", "Bo"], turns=turns, questions=asked)
    assert check(store, "en-chat-01") == [], check(store, "en-chat-01")
    asked[0]["near"] = asked[0]["evidence"] * 2
    assert check(store, "en-chat-01") == ["repeated or unknown turn q01"]
    asked[0]["near"] = [f"S{1 + 0 % 13:02d}:05", f"S{1 + 0 % 13:02d}:06"]
    assert "near q01" in check(store, "en-chat-01", second=True)  # two near turns pass round one only
    print("selftest passed")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
        raise SystemExit
    folder = sys.argv[1] if sys.argv[1:] else "pilot"
    paths = sorted((HERE / folder).glob("*.json"))
    failed = not paths  # nothing to check is not a pass
    names = Counter()
    for path in paths:
        try:
            store = json.loads(path.read_text(encoding="utf-8-sig"))
        except ValueError:  # someone may still be writing it
            store = None
        if not isinstance(store, dict):
            failed = True
            print(path.name, "is not a complete library")
            continue
        names.update(set(store.get("people") or []) - {"Assistant"})
        problems = check(store, path.stem, second=folder != "pilot")
        failed |= bool(problems)
        print(path.name, len(store.get("turns") or []), "turns", len(store.get("questions") or []), "questions",
              "OK" if not problems else problems[:20])
    shared = sum(n > 1 for n in names.values())
    if shared:
        print(shared, "names are used by more than one store")
    raise SystemExit(failed or bool(shared))
