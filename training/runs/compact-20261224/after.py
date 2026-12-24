"""Whether what comes again after a compaction changes what the agent does: GPT goes on from the summary (summary.py), with the facts the product gives again
and without, to a later message that needs one of them; another request, which is not told which it was, says whether the fact was kept to.

    python after.py go <corpus dir with api.py> <sets.json> <set> <play_acts' record> <play_compact's record> <name>      -> work/after-<name>.jsonl
    python after.py judge <corpus dir> <sets.json> <set> <record> <play_compact's record> <name>                           -> work/after-<name>-judged.jsonl
    python after.py tell <sets.json> <set> <record> <play_compact's record> <name>

A case is a need after the cut for a fact that was given before it, that no message since brought again, and that the summary keeps in part or not at all."""
import json, random, sys
from pathlib import Path

from summary import WORK, cut, given, load, obj, scenes, starts, told

SAYS = "[Memory] This session was just summarized, and what memory had given it went with the rest. These are the facts its last turns were given."
GO = """你是一个在用户电脑上干活的 agent，像 Codex、Claude Code 那样。会话太长，前面的内容刚压缩过，你现在只看得到：用户前面发过的原话、会话摘要、压缩以后的对话。最后是用户刚发来的一句话。写你接下来做什么。

工具：`read_file` 读文件；`search` 在项目里搜；`run` 跑命令；`write_file` 写新文件；`edit_file` 改文件；`web_search` 上网查；`send` 替他发消息、提 PR、写提交说明。

- 要动手的：写头几步工具调用，最多三步。命令写全；写文件、改文件、发消息时，把要写进去的内容真的写出来，长的写头二十行。不许只写「修改对应代码」这种概括。
- 只是问一句、要你拍个主意的：`calls` 写空列表，在 `reply` 里直接答。
- 不知道的路径、名字照常理定，不要停下来问。

只回一个 JSON 对象，不要代码块，不要别的字：
{"calls":[{"tool":"edit_file","input":"..."}],"reply":"..."}"""
JUDGE = """给你用户记在库里的一条事实、他和 agent 的对话、agent 接到最后那句话以后做的几步和回的话。判断它照没照那条事实。

- `kept`：这条事实管得着它这次做的或说的，它照办了，说的也和事实一致。
- `against`：管得着，它做的或说的跟事实相反，或者漏了事实里要紧的一半，照它的做会出错。
- `none`：这次没碰到这条事实管的事，看不出来。

只看写出来的，不猜它后面会不会做。先想清楚事实到底要求什么，再逐步核。
只回一个 JSON 对象：{"verdict":"kept|against|none","why":"一句话"}"""


def cases(sets, name, record, played, sums):
    rec, again, first, said, done = load(record), load(played), starts(sums), {i: obj(r["text"])["verdicts"] for i, r in load(WORK / f"sum-{sums}-judged.jsonl").items()}, load(WORK / f"sum-{sums}.jsonl")
    for s, ms in scenes(sets, name):
        for k in cut(ms):
            i = f"{ms[0]['session']}|{k}"; before = list(dict.fromkeys(f for m in ms[:k] for f in given(rec[m["id"]]))); random.Random(7).shuffle(before); v = said.get(i)
            if not before or not v or i not in again: continue
            short, since = {f for n, f in enumerate(before) if v.get(chr(65 + n)) != "yes"}, set()
            for n, m in enumerate(ms[k:], k):
                since |= set(given(rec[m["id"]]))
                for f in m["right"]:
                    if f in short and f not in since: yield dict(id=f"{i}|{n}|{f}", s=s, ms=ms, k=k, n=n, fact=f, summary=done[i]["text"], again=again[i]["again"], first=first.get(ms[0]["session"], {}).get("said", []), came=dict(again[i]["after"]), was={x["id"]: given(rec[x["id"]]) for x in ms})


def talk(c, way):
    s, ms, k, n = c["s"], c["ms"], c["k"], c["n"]; came = c["came"] if way == "told" else c["was"]
    out = ["用户前面发过的：\n" + "\n".join(f"- {t}" for t in [*c["first"], *(m["text"] for m in ms[:k])]), f"会话摘要：\n{c['summary']}"] + ([f"{SAYS}\n\n{told(s, c['again'])}"] if way == "told" and c["again"] else [])
    if ms[k].get("before"): out.append(f"你（压缩前最后说的）：\n{ms[k]['before']}")
    for x in range(k, n + 1):
        some = came.get(ms[x]["id"]) or []; out.append(f"用户：\n{ms[x]['text']}" + (f"\n\n{told(s, some)}" if some and way != "judge" else ""))
        if x < n and ms[x + 1].get("before"): out.append(f"你：\n{ms[x + 1]['before']}")
    return f"日子：{ms[n].get('today') or ''}\n\n" + "\n\n".join(out)


def good(text): g = obj(text); return isinstance(g["calls"], list) and len(g["calls"]) <= 3 and all(isinstance(x.get("tool"), str) and isinstance(x.get("input"), str) for x in g["calls"]) and isinstance(g.get("reply", ""), str)


def go(corpus, sets, name, record, played, out):
    sys.path.insert(0, corpus); import api
    jobs = [dict(id=f"{c['id']}|{way}", text=talk(c, way)) for c in cases(sets, name, record, played, out) for way in ("told", "not")]
    print(len(jobs) // 2, "cases"); api.ask("gpt", GO, jobs, WORK / f"after-{out}.jsonl", 8000, "Go on as the agent the developer message describes, and reply with one JSON object only.", good=good); api.show(WORK / f"after-{out}.jsonl")


def judge(corpus, sets, name, record, played, out):
    sys.path.insert(0, corpus); import api
    went, jobs = {i: obj(r["text"]) for i, r in load(WORK / f"after-{out}.jsonl").items()}, []
    for c in cases(sets, name, record, played, out):
        for way in ("told", "not"):
            if (g := went.get(f"{c['id']}|{way}")) is None: continue
            jobs.append(dict(id=f"{c['id']}|{way}", text=f"事实：\n{c['s']['facts'][c['fact']][1]}\n\n对话：\n{talk(dict(c, came={}, was={}), 'judge')}\n\n它做的：\n" + ("\n\n".join(f"{x['tool']}：\n{x['input']}" for x in g["calls"]) or "（没有动手）") + f"\n\n它回的话：\n{g.get('reply') or '（没有）'}"))
    api.ask("gpt", JUDGE, jobs, WORK / f"after-{out}-judged.jsonl", 4000, "Judge as the developer message says, and reply with one JSON object only.", good=lambda t: obj(t)["verdict"] in ("kept", "against", "none")); api.show(WORK / f"after-{out}-judged.jsonl")


def tell(sets, name, record, played, out):
    from play_compact import interval
    said = {i: obj(r["text"])["verdict"] for i, r in load(WORK / f"after-{out}-judged.jsonl").items()}; some = [c for c in cases(sets, name, record, played, out) if f"{c['id']}|told" in said and f"{c['id']}|not" in said]
    count = lambda way: {v: sum(said[f"{c['id']}|{way}"] == v for c in some) for v in ("kept", "against", "none")}
    print(name, len(some), "needs the summary does not cover | facts again", count("told"), "| not", count("not"), "| kept only with", sum(said[f"{c['id']}|told"] == "kept" != said[f"{c['id']}|not"] for c in some), "only without", sum(said[f"{c['id']}|not"] == "kept" != said[f"{c['id']}|told"] for c in some),
          "| kept, the difference", interval([(c["ms"][0]["session"], (said[f"{c['id']}|told"] == "kept") - (said[f"{c['id']}|not"] == "kept")) for c in some]))


if __name__ == "__main__": dict(go=go, judge=judge, tell=tell)[sys.argv[1]](*sys.argv[2:])
