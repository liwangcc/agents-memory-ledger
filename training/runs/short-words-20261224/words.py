"""The writers' words, checked for form; ids and labels only, no word is printed.   python words.py <facts.json> <words.jsonl> ..."""
import collections, json, re, sys
from pathlib import Path

facts = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for path in sys.argv[2:]:
    words, bad = [json.loads(l) for l in Path(path).read_text(encoding="utf-8-sig").splitlines() if l.strip()], []
    for w in words:
        zh = len(re.findall("[一-鿿]", w["q"])); text = lambda n: " ".join([facts[n][0], facts[n][1]]).lower(); right, maybe = set(w["right"]), set(w["maybe"])
        if not (right | maybe) <= set(facts): bad.append((w["id"], "no such fact")); continue
        if right & maybe: bad.append((w["id"], "both right and maybe"))
        if zh > 4 or " " in w["q"].strip() or not w["q"].strip(): bad.append((w["id"], "too long"))
        if w["literal"] != any(w["q"].lower() in text(n) for n in right): bad.append((w["id"], f"literal is {not w['literal']}"))
        if w["kind"] not in ("zh2", "zh4", "en", "name"): bad.append((w["id"], "kind"))
    held = collections.Counter(n for w in words for n in w["right"])
    print(f"{Path(path).stem}: {len(words)} words, {len({w['q'].lower() for w in words})} different, kinds {dict(collections.Counter(w['kind'] for w in words))}, without an answer {sum(not w['right'] for w in words)}, not in the fact {sum(bool(w['right']) and not w['literal'] for w in words)}, facts a word {sum(map(len, (w['right'] for w in words))) / max(1, sum(bool(w['right']) for w in words)):.1f}, facts reached {len(held)} of {len(facts)}", bad)
