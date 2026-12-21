"""Writer drafts against WRITER.md: format, counts, and the mechanical checks the spec promises. Prints ids, never text.

    python check.py gpt.jsonl qwen.jsonl
    python check.py gpt-3.jsonl             the long-fact batch (WRITER-LONG.md)
    python check.py selftest
"""
import json
from pathlib import Path
import re
import sys
import tempfile

HERE = Path(__file__).resolve().parent
QUOTA = {"plain": 30, "conditional": 20, "general": 20, "term": 15, "twohop": 15}
FILES = {"gpt.jsonl": ("G", 1, 100, 1), "qwen.jsonl": ("Q", 1, 100, 1), "gpt-2.jsonl": ("G", 101, 500, 4),
         "gpt-3.jsonl": ("G", 501, 600, 1, (100, 200, 240, 300)), "gpt-4.jsonl": ("G", 601, 1000, 4, (50, 130, 220, 320))}
# prefix, ids, quota x, and for a batch of facts as long as stored ones: the shortest a fact may be, the most its
# lower quartile, the least its median and the least its upper quartile may be. gpt-3 was aimed at one store with a
# median of 292 characters; a second, younger store came back at 77. gpt-4 spreads over both and leans long: facts
# grow as they are merged and updated, and the first store is the one that has been used longest.
FIELDS = {"twohop": {"id", "kind", "family", "bridge", "fact", "other", "yes"}}
PAIR = {"id", "kind", "family", "fact", "yes", "no"}
FILLER = {"我们", "一下", "这个", "可以", "那个", "什么", "怎么", "是不", "不是", "一个", "的话", "现在", "帮我", "我的",
          "你们", "他们", "还是", "就是", "要是", "如果", "时候", "的时", "一般", "通常"}
STOP = {"the", "and", "for", "with", "our", "you", "are", "was", "what", "how", "can", "does", "that", "this", "from",
        "will", "should", "when", "who", "which", "have", "has", "not", "but", "any", "all", "into", "about", "your",
        "usually", "typically", "generally", "normally", "there", "their", "they", "them", "need", "needs"}
GENERAL = re.compile(r"一般|通常|平常|一向|惯例|usually|typically|generally|normally|in general", re.I)


def shared(a, b):
    """CJK bigrams and English content words both texts use, minus filler."""
    def grams(t):
        t = t.lower()
        out = {w for w in re.findall(r"[a-z][a-z0-9-]{2,}", t) if w not in STOP}
        for run in re.findall(r"[一-鿿]+", t):
            out |= {run[i:i + 2] for i in range(len(run) - 1)}
        return out - FILLER
    return grams(a) & grams(b)


def twohop_leak(r):
    """The bridged entity's name (in bridge and fact) or what only `other` says, showing up in the user's words."""
    linked = shared(r["bridge"], r["fact"])
    only_other = shared(r["other"], r["other"]) - shared(r["other"], r["fact"])
    return shared(r["yes"], r["yes"]) & (linked | only_other)


def trigrams(t):
    t = re.sub(r"\s+", "", t.lower())
    return {t[i:i + 3] for i in range(len(t) - 2)}


def check(path, prefix, first=1, last=100, scale=1, earlier=(), long=False):
    rows, problems = [], []
    low, high = (long[0], 450) if long else (6, 200)  # long: what stored facts measure, up to the service's 500
    for n, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            problems.append(f"line {n}: blank")
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            problems.append(f"line {n}: not JSON")
    ids = [r.get("id") for r in rows]
    want = [f"{prefix}{i:03d}" for i in range(first, last + 1)]  # G1000 is the one id of four digits
    if ids != want:
        problems.append(f"ids: {len(rows)} rows, missing {sorted(set(want) - set(ids))[:5]}, extra {sorted(set(ids) - set(want))[:5]}")
    counts = {k: sum(r.get("kind") == k for r in rows) for k in QUOTA}
    if counts != {k: v * scale for k, v in QUOTA.items()}:
        problems.append(f"counts {counts}")
    fam = {}
    flags = {k: [] for k in ("plain_yes_overlap", "plain_no_low_overlap", "general_word_missing", "twohop_name_in_yes",
                             "length", "family_over_3")}
    for r in rows:
        need = FIELDS.get(r.get("kind"), PAIR)
        if set(r) != need:
            problems.append(f"{r.get('id')}: fields {sorted(set(r) ^ need)}")
            continue
        fam[r["family"]] = fam.get(r["family"], 0) + 1
        mem = [r[k] for k in ("bridge", "fact", "other") if k in r]
        msg = [r[k] for k in ("yes", "no") if k in r]
        if any(not low <= len(m) <= high for m in mem) or any(not 4 <= len(m) <= 180 for m in msg) \
                or any("\n" in v for v in mem + msg):
            flags["length"].append(r["id"])
        if r["kind"] == "plain":
            yes, no = len(shared(r["yes"], r["fact"])), len(shared(r["no"], r["fact"]))
            cap = 4 if long else 0  # a long fact shares ordinary words with any sentence: `no` must still share more
            if yes > cap:
                flags["plain_yes_overlap"].append(r["id"])
            if no < (yes + cap if long else 1):
                flags["plain_no_low_overlap"].append(r["id"])
        if r["kind"] == "general" and not (GENERAL.search(r["yes"]) and GENERAL.search(r["no"])):
            flags["general_word_missing"].append(r["id"])
        if r["kind"] == "twohop" and twohop_leak(r):
            flags["twohop_name_in_yes"].append(r["id"])
        if long and r["kind"] == "twohop" and not 3 / 4 <= len(r["other"]) / len(r["fact"]) <= 4 / 3:
            flags["length"].append(r["id"])  # the other person's record must not be told apart by its size
    flags["family_over_3"] = [f for f, n in fam.items() if n > 3]
    sizes = sorted(len(r["fact"]) for r in rows if isinstance(r.get("fact"), str))
    if long and sizes:  # the first batch allowed 200 characters and came back at a median of 20
        quarter, median, upper = (sizes[len(sizes) * k // 4] for k in (1, 2, 3))
        if not (quarter <= long[1] and long[2] <= median <= long[2] + 100 and upper >= long[3]):
            problems.append(f"fact lengths: quartiles {quarter}, {median}, {upper}")
        longer = [len(r["no"]) > len(r["yes"]) for r in rows if isinstance(r.get("no"), str) and isinstance(r.get("yes"), str)]
        if longer and not .35 <= sum(longer) / len(longer) <= .65:  # the pilot: 75 of 85, the label read off the length
            problems.append(f"`no` is the longer message in {sum(longer)} of {len(longer)} groups")
    texts = [(r["id"], k, r[k]) for r in rows for k in ("fact", "yes", "no") if k in r]
    old = [(r["id"], k, r[k]) for e in earlier for r in map(json.loads, Path(e).read_text(encoding="utf-8-sig").splitlines())
           for k in ("fact", "yes", "no") if k in r]
    grams = {(i, k): trigrams(x) for i, k, x in texts + old}
    jac = lambda a, b: len(grams[a] & grams[b]) / max(1, len(grams[a] | grams[b]))
    near = sorted({(a, b) for n, (a, ka, _) in enumerate(texts) for b, kb, _ in texts[n + 1:] + old
                   if a != b and ka == kb and jac((a, ka), (b, kb)) >= 0.5})
    english = sum(bool(re.search(r"[A-Za-z]{4,}", r.get("yes", ""))) for r in rows)
    return dict(rows=len(rows), problems=problems, counts=counts, families=len(fam), english_yes=english,
                near_duplicate_pairs=near, **{k: v for k, v in flags.items()})


def selftest():
    assert shared("我妈扁桃体又发炎了", "用户的母亲对青霉素过敏") == set()
    assert "青霉" in shared("青霉素是谁发现的", "用户的母亲对青霉素过敏")
    assert shared("帮我看一下", "帮我做一下") == set()
    assert GENERAL.search("代码评审一般要几个人") and not GENERAL.search("代码评审要几个人")
    ex = dict(bridge="白鹭小队这周的值班组长是程砚。", fact="程砚请假时由甘棠代班。", other="顾檀请假时由方岑代班。",
              yes="白鹭小队组长要是请假了，谁来顶")
    assert not twohop_leak(ex) and twohop_leak(dict(ex, yes="程砚要是请假了谁来顶"))
    with tempfile.TemporaryDirectory() as tmp:
        row = dict(id="G501", kind="plain", family="x", fact="甲" * 99, yes="帮我看一下", no="帮我做一下")
        (Path(tmp) / "f").write_text(json.dumps(row), encoding="utf-8")
        assert check(Path(tmp) / "f", "G", 501, 501, long=(100, 200, 240, 300))["length"] == ["G501"]
        assert check(Path(tmp) / "f", "G", 501, 501)["length"] == []
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    for name in sys.argv[1:] if sys.argv[1] != "selftest" else []:
        prefix, first, last, scale, *long = FILES[name]
        earlier = [HERE / f for f, spec in FILES.items() if spec[0] == prefix and spec[1] < first]
        print(name, json.dumps(check(HERE / name, prefix, first, last, scale, earlier, *long), ensure_ascii=False, indent=1))
