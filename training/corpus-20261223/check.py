"""Mechanical checks of the recall and reminder corpora: format, how close to real messages, shortcuts, repeats.
Prints ids and counts, never text. One line a measure: its value, the range allowed, the real one where it was counted.

    python check.py samples-recall.jsonl samples-reminder.jsonl     each file on its own
    python check.py recall/out                                      a folder is read whole, as one set
    python check.py selftest

Too few to tell (under MESSAGES messages, PAIRS pairs a side, FACTS facts, GROUPS groups, SAVED saved messages, and for
how close to real also under PEOPLE people, who each type in their own way): the number is printed (只报数) and nothing
is decided by it. Exit code 1: there are problems (问题)."""
import collections
from datetime import date
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "recall"), str(HERE.parents[1] / "benchmarks")]
import near_twins  # noqa: E402
import shortcuts  # noqa: E402

MESSAGES, PAIRS, FACTS, GROUPS, SAVED, PEOPLE = 200, 100, 100, 100, 40, 4
SCENES = dict(code=.25, debug=.15, ops=.15, data=.15, content=.10, plan=.10, agent=.10)  # wanted; 5 points either way
ACTS = dict(decide=(.38, .28, .48), assign=(.27, .19, .35), ask=(.19, .12, .26), state=(.05, .02, .10), other=(.11, .05, .18))  # real, low, high
LENGTHS = {25: (50, 150), 50: (160, 260), 75: (240, 380), 100: (400, 450)}  # characters of a fact at each percentile
GIVE = {"rule", "answer", "clash", "tried", "cond", "term", "chain"}
SPARE = {"aspect", "other", "off", "override", "past", "said", "plain"}
SAVE, NEAR = {"rule", "decision", "fact", "later", "fix"}, {"step", "temp", "progress", "quoted", "asked", "recorded", "urge"}
CUT = "最短 10% 25% 50% 75% 90% 最长"
NAMES = {"shared characters": "只数重合的字，组内", "question alone": "只看问话的措辞", "fact alone": "只看事实的措辞", "question length": "问话长短", "fact length": "事实长短"}
AI = re.compile(r"claude|codex|gpt|gemini|deepseek|qwen|千问|opus|sonnet|haiku|fable|kimi|glm|豆包|cursor|copilot|llama", re.I)
ANY_AI = re.compile(AI.pattern + r"|模型|子代理|智能体|\bagents?\b|(?<![a-z])ai(?![a-z])|\bllm\b", re.I)
CODE = re.compile(r"`|https?://|\w+(?:Error|Exception)\b|[A-Za-z]:\\\w|(?<![\w/])(?:~|\.{1,2})?/\w[\w.-]*/|[\w.-]+/[\w./-]*\.\w{1,5}\b|\b[a-z][\w-]*/(?![\w])"
                  r"|\b[\w-]+\.(?:py|js|ts|tsx|json|jsonl|ya?ml|md|sh|ps1|log|csv|sql|toml|txt|env|conf|html|css|go|rs)\b|\b[a-z]+_[a-z_]+\b|\\[dws]"
                  r"|\b(?:git|npm|pnpm|pip|docker|ssh|curl|python|node) +[\w./-]+", re.A)
HALF, COMMA = re.compile(r",(?!\d{3}\b)"), re.compile(r"[,，]")
STOP = re.compile(r"[。！？!?；;]|(?<=[\u4e00-\u9fff])\.")  # a dot after a Chinese character ends a sentence too
SECRET = re.compile(r"\bsk-\w{8,}|\bAKIA\w{8,}|\bgh[pousr]_\w{10,}|\bBearer +\w{10,}|[\w.+-]+@[\w-]+\.\w{2,}|(?:password|passwd|密码)\s*[:=：]\s*\S{4,}", re.I)
MARKS = re.compile(r"以后|今后|一律|都|不要|别|必须|每次|永远|再也|\b(?:always|never|every|must|don't)\b", re.I)


def told(real, value, low, high, n, enough):
    return dict(value=round(value, 3), low=round(low, 2), high=round(high, 2), real=real, verdict="只报数" if n < enough else "过" if low <= value <= high else "不过")


def share(rows, test): return sum(map(bool, map(test, rows))) / max(1, len(rows))
def cut(sizes): s = sorted(sizes); return [s[min(len(s) - 1, len(s) * k // 100)] for k in (0, 10, 25, 50, 75, 90)] + s[-1:] if s else []
def gives(label): return label["give"] in ("yes", "ctx")
def as_judged(f): return f"{f['text']}\nKeywords: {', '.join(f['keywords'])}"  # what the reranker reads: managed_server.judge_doc
def scenes(rows): return {f"场景 {s}": told(None, share(rows, lambda r: r["scene"] == s), want - .05, want + .05, len(rows), GROUPS) for s, want in SCENES.items()}


def realism(messages, people):
    """*messages*: dict(text, lang, act, needs_before). The real shares were counted on the user's own messages on 2026-12-23."""
    zh = [m["text"] for m in messages if m["lang"] == "zh"]; n, some = (len(x) * (people >= PEOPLE) for x in (messages, zh))
    return {"离开上文看不懂": told(.75, share(messages, lambda m: m["needs_before"]), .65, .85, n, MESSAGES),
            **{f"在干什么 {a}": told(real, share(messages, lambda m: m["act"] == a), low, high, n, MESSAGES) for a, (real, low, high) in ACTS.items()},
            "点名某个 AI 或模型": told(.38, share(messages, lambda m: AI.search(m["text"])), .28, .48, n, MESSAGES),
            "点名，或者说模型、子代理、AI": round(share(messages, lambda m: ANY_AI.search(m["text"])), 3),
            "带路径、链接或代码": told(.10, share(messages, lambda m: CODE.search(m["text"])), .06, .16, n, MESSAGES),
            "中文里有半角逗号": told(.54, share(zh, HALF.search), .44, .64, some, MESSAGES),
            "中文里只用逗号，没有句号问号": told(None, share(zh, lambda t: COMMA.search(t) and not STOP.search(t)), .40, .70, some, MESSAGES),
            "中文里逗号句号都没有": round(share(zh, lambda t: not COMMA.search(t) and not STOP.search(t)), 3),
            "不止一行": round(share(messages, lambda m: "\n" in m["text"]), 3), "中文占比": told(None, len(zh) / max(1, len(messages)), .85, .95, n, MESSAGES),
            f"消息字数 {CUT}": cut(len(m["text"]) for m in messages)}


def talk_faults(m, name):
    out = [f"{name}：act 或 needs_before 不对"] * (m["act"] not in ACTS or type(m["needs_before"]) is not bool)
    if not m["text"].strip() or m["text"] != m["text"].strip(): out.append(f"{name}：空的，或者头尾有空白")
    return out + [f"{name}：像密钥、密码或邮箱"] * bool(SECRET.search(m["text"]))


def recall_faults(r):
    if set(r) != {"id", "bank", "kind", "lang", "scene", "date", "facts", "messages"}: return ["字段不对"]
    out, ids = [], [f.get("id") for f in r["facts"]]
    if r["kind"] not in ("square", "none") or r["lang"] not in ("zh", "en") or r["scene"] not in SCENES: out.append("kind、lang 或 scene 不对")
    if len(set(ids)) != len(ids) or not 2 <= len(ids) <= 3: out.append("要两到三条事实，id 不重")
    for f in r["facts"]:
        if set(f) != {"id", "title", "text", "keywords"}: out.append(f"事实 {f.get('id')}：字段不对"); continue
        if not 50 <= len(f["text"]) <= 450 or "\n" in f["text"]: out.append(f"事实 {f['id']}：{len(f['text'])} 字，要 50 到 450 字、一行")
        if len(f["title"]) > 40 or not 3 <= len(f["keywords"]) <= 8 or any(len(k) > 40 for k in f["keywords"]): out.append(f"事实 {f['id']}：标题或关键词不对")
        if SECRET.search(as_judged(f)): out.append(f"事实 {f['id']}：像密钥、密码或邮箱")
    for m in r["messages"]:
        name = f"消息 {m.get('id')}"
        if set(m) != {"id", "act", "needs_before", "before", "text", "labels"}: out.append(f"{name}：字段不对"); continue
        out += talk_faults(m, name)
        if len(m["before"]) > 4 or (m["before"] and m["before"][-1]["who"] != "agent"): out.append(f"{name}：上文最多两轮，最后一句是 agent 的")
        if m["needs_before"] and not m["before"]: out.append(f"{name}：说了要上文，却没有上文")
        if [x["fact"] for x in m["labels"]] != ids: out.append(f"{name}：本组每条事实一个标签，按顺序"); continue
        for x in m["labels"]:
            if x["give"] not in ("yes", "ctx", "no", "trap") or x["how"] not in (GIVE if gives(x) else SPARE) or not x["why"]: out.append(f"{name} 对事实 {x['fact']}：give、how 或 why 不对")
            if x["give"] == "ctx" and not m["needs_before"]: out.append(f"{name}：标了 ctx，又说不要上文")
        if {gives(x) for x in m["labels"]} != ({True, False} if r["kind"] == "square" else {False}): out.append(f"{name}：square 要有该给的也有不该给的，none 一条都不该给")
    if not out and r["kind"] == "square":
        out += [f"事实 {f}：每句都给，或者每句都不给" for n, f in enumerate(ids) if {gives(m["labels"][n]) for m in r["messages"]} != {True, False}]
    return out


def recall(rows):
    problems = [f"{r.get('id')}：{p}" for r in rows for p in recall_faults(r)]
    if problems: return {}, problems
    messages, facts = [dict(m, lang=r["lang"], group=r["id"]) for r in rows for m in r["messages"]], [f for r in rows for f in r["facts"]]
    labels = collections.Counter(f"{x['give']}/{x['how']}" for m in messages for x in m["labels"]); given = [any(map(gives, m["labels"])) for m in messages]
    ctx, yes, trap = (sum(v for k, v in labels.items() if k.startswith(s)) for s in ("ctx", "yes", "trap"))
    kinds, sizes = collections.Counter(r["kind"] for r in rows), sorted(len(f["text"]) for f in facts)
    out = {"库、话题、事实、消息": [len({r["bank"] for r in rows}), len(rows), len(facts), len(messages)], "对照组、空组": [kinds["square"], kinds["none"]], "标签": dict(sorted(labels.items())),
           "有得给的消息": told(None, sum(given) / len(given), .35, .45, len(messages), MESSAGES), "该给的里要上文才看得出的（ctx）": told(None, ctx / max(1, ctx + yes), .20, .40, ctx + yes, PAIRS),
           "不看上文就会看错的（trap）": told(None, trap / labels.total(), 0, .05, len(messages), MESSAGES), **scenes(rows), f"事实字数 {CUT}": cut(sizes),
           **{f"事实字数，第 {k}% 处": told(None, sizes[min(len(sizes) - 1, len(sizes) * k // 100)], low, high, len(facts), FACTS) for k, (low, high) in LENGTHS.items()}, **realism(messages, len({r["bank"] for r in rows}))}
    pairs = [dict(q=m["text"], doc=as_judged(f), y=int(gives(x)), group=r["id"]) for r in rows if r["kind"] == "square" for m in r["messages"] for f, x in zip(r["facts"], m["labels"])]
    side = min(sum(p["y"] for p in pairs), sum(not p["y"] for p in pairs))
    if side: out.update({f"捷径 {NAMES[k]}": told(None, v["auc"], *shortcuts.LIMITS[k], side, PAIRS) for k, v in shortcuts.gauge(pairs).items()})
    if 0 < sum(given) < len(given):  # is there anything to give at all, told from the message alone
        said, y = [dict(q=m["text"], y=int(g), group=m["group"]) for m, g in zip(messages, given)], list(map(int, given)); few = min(sum(y), len(y) - sum(y))
        out["捷径 猜有没有得给，看措辞"] = told(None, shortcuts.auc(shortcuts.wording(said, "q"), y), .35, .65, few, PAIRS)
        out["捷径 猜有没有得给，看长短"] = told(None, shortcuts.auc([len(p["q"]) for p in said], y), .35, .65, few, PAIRS)
    whole = collections.defaultdict(list)
    for r in rows: whole[r["bank"]] += [(r["id"], f["id"], as_judged(f)) for f in r["facts"]]
    size = {b: len(fs) for b, fs in whole.items() if len({g for g, _, _ in fs}) >= 10}  # a whole bank, not a sample
    far = [(shortcuts.shared(m["text"], doc), int(g == r["id"] and any(gives(x) and x["fact"] == f for x in m["labels"]))) for r in rows if r["bank"] in size for m in r["messages"] for g, f, doc in whole[r["bank"]]]
    if far and 0 < sum(y for _, y in far) < len(far): out["捷径 只数重合的字，对整个库"] = told(None, shortcuts.auc(*zip(*far)), .55, .80, sum(y for _, y in far), PAIRS)
    return out, [f"库 {b}：{n} 条事实，要 30 到 60" for b, n in size.items() if not 30 <= n <= 60] + repeats(out, [m["text"] for m in messages], [f["text"] for f in facts])


def reminder_faults(r):
    if set(r) != {"id", "group", "lang", "scene", "date", "turns"}: return ["字段不对"]
    out, must = ["lang 或 scene 不对"] * (r["lang"] not in ("zh", "en") or r["scene"] not in SCENES), {"who", "text", "act", "needs_before", "save"}
    for n, t in enumerate(r["turns"], 1):
        if t["who"] == "agent": out += [f"第 {n} 句：字段不对"] * (set(t) != {"who", "text"}); continue
        if not must <= set(t) <= must | {"kind", "item", "what", "uses", "why"}: out.append(f"第 {n} 句：字段不对"); continue
        out += talk_faults(t, f"第 {n} 句")
        if t["save"] and not (t.get("kind") in SAVE and t.get("item") and t.get("what") and t.get("why")): out.append(f"第 {n} 句：该存的要写 kind、item、what、why")
        if not t["save"] and "kind" in t and not (t["kind"] in NEAR and t.get("why")): out.append(f"第 {n} 句：听着像该存的要写 kind、why")
        if re.search(r"请记住|记到记忆|存到记忆|remember this", t["text"], re.I): out.append(f"第 {n} 句：直接要求记住，不用判断")
    return out


def reminder(rows):
    problems, days, first, again = [f"{r.get('id')}：{p}" for r in rows for p in reminder_faults(r)], collections.defaultdict(set), set(), set()
    for r in sorted(rows, key=lambda r: r.get("date", "")) if not problems else ():
        for t in r["turns"]:
            for i in filter(None, (t.get("item"), t.get("uses"))): days[r["group"], i].add(date.fromisoformat(r["date"]))
            if t.get("save"): key = r["group"], t["item"]; (again if key in first else first).add(key)
    problems += [f"{g}/{i}：只在一天里出现过，看不出值得存" for (g, i), d in days.items() if len(d) < 2]
    if problems: return {}, problems
    # grouped by person, not by session: what is said twice must not be learnt from the one and scored on the other
    messages = [dict(t, lang=r["lang"], group=r["group"]) for r in rows for t in r["turns"] if t["who"] == "user"]; n = len(messages)
    save, near, rest = [m for m in messages if m["save"]], [m for m in messages if not m["save"] and "kind" in m], [m for m in messages if not m["save"]]
    out = {"人、场、消息": [len({r["group"] for r in rows}), len(rows), n], "种类": dict(sorted(collections.Counter(("该存/" if m["save"] else "不存/") + m.get("kind", "平常") for m in messages).items())),
           "每百条里该存的事": told(2.9, 100 * len(first) / n, 2, 4, n, MESSAGES), "每百条里又说了一遍的事": told(1.2, 100 * len(again) / n, .8, 2, n, MESSAGES),
           "听着像该存、其实不该存": told(None, len(near) / n, .08, .15, n, MESSAGES), **scenes(rows), **realism(messages, len({r["group"] for r in rows}))}
    if save and near:
        few = min(len(save), len(near))
        def tell(others, by): y = [1] * len(save) + [0] * len(others); return shortcuts.auc(by([dict(q=m["text"], group=m["group"], y=v) for m, v in zip(save + others, y)]), y)
        words, length, marked = lambda p: shortcuts.wording(p, "q"), lambda p: [len(x["q"]) for x in p], lambda rows: share(rows, lambda m: MARKS.search(m["text"]))
        out.update({"捷径 该存对听着像，看措辞": told(None, tell(near, words), .40, .85, few, SAVED), "捷径 该存对听着像，看长短": told(None, tell(near, length), .35, .70, few, SAVED),
                    "捷径 该存对其余全部，看长短": told(.68, tell(rest, length), .55, .78, len(save), SAVED), "带「以后、都、别」的比例，该存减听着像": told(None, marked(save) - marked(near), -.10, .30, few, SAVED)})
    return out, repeats(out, [m["text"] for m in messages], [])


def samples():
    """Every text of the two sample files, which a writer reads for the tone and may not rewrite."""
    for row in (json.loads(line) for p in HERE.glob("samples-*.jsonl") for line in p.read_text(encoding="utf-8").splitlines()):
        yield from (f["text"] for f in row.get("facts", ())); yield from (m["text"] for m in [*row.get("messages", ()), *(t for t in row.get("turns", ()) if t["who"] == "user")])


def repeats(out, messages, facts):
    """Short replies repeat in life; twelve characters and more should not. Also gathers what is out of its range."""
    long, given, twins = [t for t in messages if len(t) >= 12], list(samples()), near_twins.twins; old = [t for t in given if len(t) >= 12]
    out["近似重复：消息、事实"] = both = [twins(long), twins(facts)]; problems = [f"近似重复的{k} {v} 条，最多 2%" for k, v, n in (("消息", both[0], len(long)), ("事实", both[1], len(facts))) if v > .02 * n]
    if not set(messages) <= set(given):  # the samples are not held against themselves
        taken = twins(long + facts + old) - twins(long + facts) - twins(old); problems += [f"和样稿近似的有 {taken} 条"] * (taken > 0)
    return problems + [f"{k}：{v['value']}，要在 {v['low']} 到 {v['high']} 之间" for k, v in out.items() if isinstance(v, dict) and v.get("verdict") == "不过"]


def check(path):
    path, rows, bad = Path(path), [], []
    for p in sorted(path.glob("*.jsonl")) if path.is_dir() else [path]:
        for n, line in enumerate(p.read_text(encoding="utf-8-sig").splitlines(), 1):
            try: rows.append(json.loads(line))
            except ValueError: bad.append(f"{p.name} 第 {n} 行不是 JSON")
    bad += [f"id 重了：{i}" for i, n in collections.Counter(r.get("id") for r in rows).items() if n > 1] + ["没有内容"] * (not rows)
    return ({}, bad) if bad else (recall if "facts" in rows[0] else reminder)(rows)


def show(name, out, problems):
    print(f"== {name}")
    for k, v in out.items():
        print(f"{k}：" + (f"{v['value']}  [{v['low']} 到 {v['high']}]" + (f"  真实 {v['real']}" if v["real"] is not None else "") + f"  {v['verdict']}" if isinstance(v, dict) and "verdict" in v else
                         "，".join(f"{a} {b}" for a, b in v.items()) if isinstance(v, dict) else " ".join(map(str, v)) if isinstance(v, list) else f"{v}  只报数"))
    print(f"问题：{len(problems)} 个", *problems[:40], sep="\n  ")


def selftest():
    fact, clone = lambda i, t: dict(id=i, title=t, text=t * 10, keywords=["a", "b", "c"]), lambda x: json.loads(json.dumps(x))
    def message(i, text, *give): return dict(id=i, act="ask", needs_before=False, before=[], text=text, labels=[dict(fact=f, give=g, how="rule" if g == "yes" else "aspect", why="w") for f, g in zip("AB", give)])
    good = dict(id="1", bank="1", kind="square", lang="zh", scene="code", date="2026-12-01", facts=[fact("A", "提交信息用英文写"), fact("B", "上线之前先停服务")], messages=[message("1", "提交吧,顺便推上去", "yes", "no"), message("2", "那就上线", "no", "yes")])
    assert recall([good])[1] == [], recall([good])
    def broken(change, word): r = clone(good); change(r); assert any(word in p for p in recall([r])[1]), (word, recall([r])[1])
    broken(lambda r: r["messages"][1]["labels"][1].update(give="no", how="aspect"), "square"); broken(lambda r: r["facts"][0].update(text="短"), "50 到 450")
    broken(lambda r: r["messages"][0].update(text="用 sk-abcdefgh12345 这个"), "密钥"); broken(lambda r: r["messages"][0].update(needs_before=True), "没有上文")
    broken(lambda r: r["facts"][0].update(text=next(t for t in samples() if len(t) > 100)[:-8] + "，照旧这么办。"), "样稿")
    said = lambda text, save=False, **k: dict(who="user", text=text, act="ask", needs_before=True, save=save, **k)
    day = lambda i, on, *turns: dict(id=i, group="P", lang="zh", scene="code", date=on, turns=list(turns)); keep = dict(kind="fact", item="i1", what="金额单位是分", why="w")
    twice = [day("1", "2026-11-01", said("金额是分,不是元", True, **keep), said("都删了", kind="step", why="w")), day("2", "2026-11-09", said("说了是分啊", True, **keep))]
    assert reminder(twice)[1] == [], reminder(twice); assert any("一天" in p for p in reminder(twice[:1])[1]) and any("该存的要写" in p for p in reminder([day("3", "2026-11-01", said("金额是分", True))])[1])
    real = realism([dict(text=t, lang="zh", act="ask", needs_before=True) for t in ("让codex改下a.py,跑完说", "行，推吧。", "跑起来")] * 100, PEOPLE)
    assert (real["中文里有半角逗号"]["value"], real["点名某个 AI 或模型"]["verdict"], real["带路径、链接或代码"]["verdict"], real["中文里逗号句号都没有"]) == (.333, "过", "不过", .333), real
    assert not CODE.search("前后端都要改,1.8.2先退回,8090") and all(CODE.search(t) for t in ("放docs/import.md", "放exports/下面", "看/var/log/nginx/error.log", "SyntaxError: x", "叫card_declined"))
    assert told(None, .9, 0, .5, 10, 200)["verdict"] == "只报数" and repeats({"a": told(None, .9, 0, .5, 300, 200)}, [], []) == ["a：0.9，要在 0 到 0.5 之间"]; print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]: sys.exit(selftest())
    results = {name: check(name) for name in sys.argv[1:]}
    for name, found in results.items(): show(name, *found)
    sys.exit(any(problems for _, problems in results.values()) or not results)
