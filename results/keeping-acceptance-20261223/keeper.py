"""The keeper's side of K-A7. Prints ids and counts, never text. The questions live in <memory dir>/keeping-acceptance-7/.
    python keeper.py dedupe <folder with part-N.jsonl> <memory dir>   overlap with the training messages and every older set
    python keeper.py blind  <memory dir>     private/blind-N.json: no labels, the two messages of a pair in different batches
    python keeper.py merge  <memory dir>     reads private/label-N.json; labels.json (ids only) here, sheet for the user in the keeper's folder
    python keeper.py seal   <memory dir> <sheet numbers the user wants, comma-separated>   K-A7.json in the keeper's folder
    python keeper.py selftest"""
import collections, hashlib, json, random, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(ROOT / "benchmarks"), str(ROOT / "training/recall")]
import near_twins, shortcuts  # noqa: E402
BATCHES, CELLS = 4, ("keep_short", "plain_short", "keep_long", "plain_long")


def parts(folder): return [json.loads(line) for n in range(1, 5) for line in (Path(folder) / f"part-{n}.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def messages(rows): return [(f"{r['id']}/{s}", r[s]) for r in rows for s in ("keep", "plain") if s in r]


def units(text):
    """A message as it is compared: the whole of it and each clause long enough to be told from chance."""
    return [g for g in (near_twins.grams(u) for u in {text, *re.split(r"[。！？!?；;，,\n]|\. ", text)}) if len(g) >= 8]


def overlap(mine, theirs):
    """{ref: the closest any unit of it comes to a unit of theirs}, Jaccard on character 3-grams, .5 and up."""
    sets, where, out = [g for t in theirs for g in units(t)], collections.defaultdict(list), {}
    for n, g in enumerate(sets):
        for gram in g: where[gram].append(n)
    for ref, text in mine:
        for g in units(text):
            for m, shared in collections.Counter(m for gram in g for m in where.get(gram, ())).items():
                v = shared / (len(g) + len(sets[m]) - shared)
                if v >= .5: out[ref] = max(out.get(ref, 0), round(v, 2))
    return out


def older(memory):
    rows = lambda p: [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    for p in sorted((ROOT / "training/keeping").glob("*.jsonl")): yield p.name, [r["text"] for r in rows(p) if "text" in r]
    yield "messages-20261222", [r[c] for r in rows(ROOT / "training/keeping/messages-20261222/messages.jsonl") for c in CELLS]
    for p in [*sorted(Path(memory).glob("keeping-acceptance*.txt")), *sorted((ROOT / "benchmarks").glob("keeping-*.txt"))]:
        yield p.name, [t.strip() for t in re.split(r"\n\s*\n", p.read_text(encoding="utf-8")) if t.strip() and not t.lstrip().startswith(("#", "["))]


def dedupe(folder, memory):
    rows = parts(folder); mine = messages(rows)
    for name, texts in older(memory):
        hit = overlap(mine, texts); print(f"{name:42s} {len(texts):5d} texts | .75 and up {sorted(k for k, v in hit.items() if v >= .75)} | .5 to .75 {sum(v < .75 for v in hit.values())}")
    print("within the set, near twins on one side:", max(near_twins.twins([r[s] for r in rows if s in r]) for s in ("keep", "plain")))
    for form in ("short", "long"):
        p = [dict(q=r[s], y=int(s == "keep"), group=r["id"]) for r in rows if r["form"] == form and "keep" in r for s in ("keep", "plain")]; y = [x["y"] for x in p]
        print(f"{form} pairs: wording AUC {shortcuts.auc(shortcuts.wording(p, 'q'), y):.3f}, length AUC {shortcuts.auc([len(x['q']) for x in p], y):.3f}")


def layout(rows):
    rng = random.Random("K-A7"); batches = [[] for _ in range(BATCHES)]
    for n, r in enumerate(rng.sample(rows, len(rows))):
        for k, (ref, text) in enumerate(messages([r])): batches[(n + k * BATCHES // 2) % BATCHES].append((ref, text))
    ids = iter(rng.sample(range(100, 1000), sum(map(len, batches))))
    return [[(f"k{next(ids)}", *item) for item in rng.sample(b, len(b))] for b in batches]


def blind(memory):
    for n, batch in enumerate(layout(parts(Path(memory) / "keeping-acceptance-7")), 1):
        (HERE / f"private/blind-{n}.json").write_text(json.dumps([dict(id=i, text=t) for i, _, t in batch], ensure_ascii=False, indent=1), encoding="utf-8"); print(f"batch {n}: {len(batch)} messages")


def merge(memory):
    home = Path(memory) / "keeping-acceptance-7"; rows = parts(home); by = {r["id"]: r for r in rows}; labels, sheet = {}, []
    for n, batch in enumerate(layout(rows), 1):
        got = json.loads((HERE / f"private/label-{n}.json").read_text(encoding="utf-8-sig"))
        if set(got) != {i for i, *_ in batch} or any(v.get("verdict") not in ("YES", "NO", "UNCERTAIN") for v in got.values()): raise SystemExit(f"batch {n}: ids or verdicts")
        (home / f"label-{n}.json").write_text(json.dumps(got, ensure_ascii=False, indent=1), encoding="utf-8")
        for i, ref, text in batch:
            author = "YES" if ref.endswith("/keep") else "NO"; labels[ref] = dict(kind=by[ref[:4]]["kind"], form=by[ref[:4]]["form"], lang=by[ref[:4]]["lang"], author=author, blind=got[i]["verdict"])
            if got[i]["verdict"] != author: sheet.append((ref, text))
    (HERE / "labels.json").write_text(json.dumps(dict(sorted(labels.items())), indent=1), encoding="utf-8", newline="\n")
    random.Random(7).shuffle(sheet)  # so that the order says nothing about who said what
    (home / "adjudicate-sheet.md").write_text("\n\n".join(["# K-A7 裁决：换一个新对话，你还想让 agent 知道这条消息里的什么吗？（想 / 不想 / ?）", *(f"**{n}.** `{ref[:4]}{'a' if ref.endswith('keep') else 'b'}`\n\n{text}" for n, (ref, text) in enumerate(sheet, 1))]) + "\n", encoding="utf-8")
    print(json.dumps(dict(agree=len(labels) - len(sheet), differ=len(sheet), by=collections.Counter(f"{labels[r]['kind']} author {labels[r]['author']} blind {labels[r]['blind']}" for r, _ in sheet)), indent=1))


def seal(memory, wanted):
    home = Path(memory) / "keeping-acceptance-7"; labels = json.loads((HERE / "labels.json").read_text(encoding="utf-8")); wanted = {int(n) for n in wanted.split(",")}
    sheet = {int(n): f"{i}/{'keep' if side == 'a' else 'plain'}" for n, i, side in re.findall(r"^\*\*(\d+)\.\*\* `(\w{4})([ab])`", (home / "adjudicate-sheet.md").read_text(encoding="utf-8"), re.M)}
    if set(sheet.values()) != {r for r, v in labels.items() if v["blind"] != v["author"]} or not wanted <= set(sheet): raise SystemExit("the sheet does not match the labels")
    for n, ref in sheet.items(): labels[ref]["user"] = "YES" if n in wanted else "NO"
    for v in labels.values(): v["final"] = v.get("user", v["author"])
    (HERE / "labels.json").write_text(json.dumps(labels, indent=1), encoding="utf-8", newline="\n")
    data = json.dumps([dict(ref=ref, text=text, y=int(labels[ref]["final"] == "YES"), **{k: labels[ref][k] for k in ("kind", "form", "lang")}) for ref, text in messages(parts(home))], ensure_ascii=False, indent=1).encode()
    (home / "K-A7.json").write_bytes(data); print({n: (ref, labels[ref]["user"]) for n, ref in sheet.items()}, collections.Counter(v["final"] for v in labels.values()), "sha256", hashlib.sha256(data).hexdigest()[:12])


def selftest():
    rows = [dict(id=f"P{n:03}", keep=f"k{n}", plain=f"p{n}") for n in range(120)] + [dict(id=f"E{n:03}", plain=f"e{n}") for n in range(120)]
    batches = layout(rows); assert sum(map(len, batches)) == 360 == len({i for b in batches for i, *_ in b}) and max(map(len, batches)) - min(map(len, batches)) <= 30, [len(b) for b in batches]
    for b in batches: assert len({ref[:4] for _, ref, _ in b}) == len(b)
    a = "请把昨天那份报表的第三页标题改成蓝色再发给我看"
    assert overlap([("x", "你好，" + a)], [a + "。谢谢"])["x"] == 1 and not overlap([("x", a)], ["周末去爬山的时候记得多带两瓶水和一件外套"])
    print("selftest ok")


if __name__ == "__main__": dict(dedupe=dedupe, blind=blind, merge=merge, seal=seal, selftest=selftest)[sys.argv[1]](*sys.argv[2:])
