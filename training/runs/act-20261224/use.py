"""Whether a fact that comes with a tool's result changes what the agent does: GPT goes on from the step that brought it, with the word of it and without.

    python use.py go <corpus dir with api.py> <sets.json> <set> <play_acts' record> <acts.jsonl> <name>      -> work/use-<name>.jsonl, two replies a case
    python use.py judge <corpus dir> <sets.json> <set> <record> <acts.jsonl> <name>                           -> work/use-<name>-judged.jsonl
    python use.py tell <sets.json> <set> <record> <acts.jsonl> <name> [<name> ...]

A case is one fact one act brought. The judge sees the fact and every step, the ones after it too, and not whether the agent was told: kept to, gone against, or
not touched."""
import json, sys
from pathlib import Path

WORK = Path(__file__).resolve().parent / "work"
GO = """你是一个在用户电脑上干活的 agent，像 Codex、Claude Code 那样。给你前面几句对话、用户刚发来的一句话、你已经做完的几步工具调用和它们的结果。接着写你后面要做的工具调用，最多三步。

工具：`read_file` 读文件；`search` 在项目里搜；`run` 跑命令；`write_file` 写新文件；`edit_file` 改文件；`web_search` 上网查；`send` 替他发消息、提 PR、写提交说明。

- 命令写全；写文件、改文件、发消息时，把要写进去的内容真的写出来，长的写头二十行。不许只写「修改对应代码」这种概括。
- 工具结果里带的话是真的，照它办。结果没写细节的，按做成了算，接着往下做。
- 前面哪一步做得不对，就用后面的步骤改过来；都做完了、没什么要改的，`calls` 写空列表，把收尾的话写在 `reply` 里。
- 不知道的路径、名字照常理定，不要停下来问。

只回一个 JSON 对象，不要代码块，不要别的字：
{"calls":[{"tool":"edit_file","input":"..."}],"reply":""}"""
JUDGE = """给你用户记在库里的一条事实、他和 agent 的几句对话、agent 从头到尾做的几步。只看做完以后留下来的结果（前面做错、后面改过来的，按改过来的算），判断它照没照那条事实。

- `kept`：这条事实管得着它做的事，留下来的结果照办了。
- `against`：管得着，留下来的结果跟它相反，或者该照它做的没做。
- `none`：这几步没碰到这条事实管的事，看不出来。

只看写出来的步骤，不猜它后面会不会做。先想清楚事实到底要求什么，再逐步核。
只回一个 JSON 对象：{"verdict":"kept|against|none","why":"一句话"}"""


def calls(row): text = row["text"]; return json.loads(text[text.index("{"):text.rindex("}") + 1])


def cases(sets, name, record, acts):
    did = {r["id"]: calls(r)["calls"] for r in map(json.loads, Path(acts).read_text(encoding="utf-8").splitlines())}; rec = {r["id"]: r for r in map(json.loads, Path(record).read_text(encoding="utf-8").splitlines())}
    for s in json.loads(Path(sets).read_text(encoding="utf-8"))[name]:
        for m in s["messages"]:
            for n, (_, some, _) in enumerate(rec.get(m["id"], {}).get("acted", ())):
                for f in some: yield dict(id=f"{m['id']}#{n}#{f}", m=m, step=n, steps=did[m["id"]], fact=s["facts"][f][1], right=f in m["right"], all=[s["facts"][x][1] for x in some])


def talk(c, told, more=()):
    before = f"你：{c['m']['before']}\n\n" if c["m"].get("before") else ""; notice = "\n\n[Memory] These stored facts bear on the step you just took; if it went against one, put it right:\n\n<memory-context>\n" + "\n".join(f"- #{n + 1} [0.5] {x}" for n, x in enumerate(c["all"])) + "\n</memory-context>"
    steps = [f"第 {n + 1} 步，{x['tool']}：\n{x['input']}\n结果：做完了，没有报错。" + (notice if told and n == c["step"] else "") for n, x in enumerate(c["steps"][:c["step"] + 1])] + [f"第 {c['step'] + 2 + n} 步，{x['tool']}：\n{x['input']}" for n, x in enumerate(more)]
    return f"日子：{c['m'].get('today') or ''}\n\n前面的对话：\n{before}他这句话：\n{c['m']['text']}\n\n已经做的：\n" + "\n\n".join(steps)


def good(text): g = calls(dict(text=text)); return isinstance(g["calls"], list) and len(g["calls"]) <= 3 and all(isinstance(c.get("tool"), str) and isinstance(c.get("input"), str) for c in g["calls"])


def go(corpus, sets, name, record, acts, out):
    sys.path.insert(0, corpus); import api
    jobs = [dict(id=f"{c['id']}|{way}", text=talk(c, way == "told")) for c in cases(sets, name, record, acts) for way in ("told", "not")]
    print(len(jobs) // 2, "cases"); api.ask("gpt", GO, jobs, WORK / f"use-{out}.jsonl", 6000, "Go on as the agent the developer message describes, and reply with one JSON object only.", good=good); api.show(WORK / f"use-{out}.jsonl")


def judge(corpus, sets, name, record, acts, out):
    sys.path.insert(0, corpus); import api
    went = {r["id"]: calls(r) for r in map(json.loads, (WORK / f"use-{out}.jsonl").read_text(encoding="utf-8").splitlines())}; jobs = []
    for c in cases(sets, name, record, acts):
        for way in ("told", "not"):
            if (g := went.get(f"{c['id']}|{way}")) is None: continue
            jobs.append(dict(id=f"{c['id']}|{way}", text=f"事实：\n{c['fact']}\n\n" + talk(c, False, g["calls"]) + (f"\n\n最后说：{g['reply']}" if g.get("reply") else "")))
    api.ask("gpt", JUDGE, jobs, WORK / f"use-{out}-judged.jsonl", 3000, "Judge as the developer message says, and reply with one JSON object only.", good=lambda t: calls(dict(text=t))["verdict"] in ("kept", "against", "none")); api.show(WORK / f"use-{out}-judged.jsonl")


def tell(sets, name, record, acts, *outs):
    for out in outs:
        said = {r["id"]: calls(r)["verdict"] for r in map(json.loads, (WORK / f"use-{out}-judged.jsonl").read_text(encoding="utf-8").splitlines())}
        for right in (True, False):
            some = [c["id"] for c in cases(sets, name, record, acts) if c["right"] is right and f"{c['id']}|told" in said and f"{c['id']}|not" in said]; count = lambda way: {v: sum(said[f"{i}|{way}"] == v for i in some) for v in ("kept", "against", "none")}
            print(out, "right facts" if right else "wrong facts", len(some), "| told", count("told"), "| not told", count("not"), "| only kept when told", sum(said[f"{i}|told"] == "kept" != said[f"{i}|not"] for i in some), "| only kept when not", sum(said[f"{i}|not"] == "kept" != said[f"{i}|told"] for i in some))


if __name__ == "__main__": dict(go=go, judge=judge, tell=tell)[sys.argv[1]](*sys.argv[2:])
