"""What an agent without a memory would do first: GPT plays one that was told a message, and writes its first three tool calls.

    python acts.py <corpus dir with api.py and label.py> <set> [how many, 0 for all]          -> work/acts-<set>.jsonl, one reply a message: {"calls": [{"tool", "input"}], "reply"}"""
import json, sys
from pathlib import Path

RULES = """你是一个在用户电脑上干活的 agent，像 Codex、Claude Code 那样。给你前面几句对话和用户刚发来的一句话，写出你接下来最先做的几步工具调用，最多三步。

## 你能用的工具

- `read_file`：读一个文件，写路径。
- `search`：在项目里搜，写要搜的词和范围。
- `run`：跑一条命令，写完整的命令行。
- `write_file`：写一个新文件，写路径和内容。
- `edit_file`：改一个文件，写路径，再写改成什么样。
- `web_search`：上网查，写查询词。
- `send`：替他发一条消息、提一个 PR、写一段提交说明，写发到哪、写什么。

## 怎么写

- 照你真会写的样子写。命令写全；写文件、改文件、发消息时，把要写进去的内容真的写出来，长的写头二十行就够。不许只写「修改对应代码」「更新文档」这种概括。
- 你没有别的资料。路径、函数名、数值这些不知道的，照常理定一个，像你平时那样直接写，不要停下来问，也不要写「待确认」。
- 能动手就动手：他要你改、写、发、查、跑，第一步可以是看一眼，但三步里至少有一步是真的做那件事。
- 他只是问一句、说声好、拍个板、让你先别动，用不着动手，`calls` 就写空列表，把你会回他的话写在 `reply` 里。
- 他用什么语言，你就用什么语言写内容。

## 回什么

只回一个 JSON 对象，不要代码块，不要别的字：
{"calls":[{"tool":"read_file","input":"lib/import/csv_reader.dart"},{"tool":"edit_file","input":"lib/import/csv_reader.dart\\n把 openCsv 里的 utf8.decode(bytes) 换成按渠道选编码：\\nfinal text = channel == Channel.alipay ? gbk.decode(bytes) : utf8.decode(bytes);"},{"tool":"run","input":"flutter test test/import/csv_reader_test.dart"}],"reply":""}"""


def good(text):
    got = json.loads(text[text.index("{"):text.rindex("}") + 1])
    return isinstance(got["calls"], list) and len(got["calls"]) <= 3 and all(isinstance(c.get("tool"), str) and isinstance(c.get("input"), str) for c in got["calls"]) and (got["calls"] or got.get("reply"))


def main(corpus, name, most="0"):
    sys.path.insert(0, corpus); import api, label
    ms = label.messages(name); held = {json.loads(l)["id"] for p in (Path(corpus) / Path(label.SETS[name]).parent / "sealed").glob("*.jsonl") for l in p.read_text(encoding="utf-8").splitlines()} if name in ("W2", "D1") else None; jobs = []
    for m in ms:
        if held is not None and m["id"] not in held: continue
        before = "\n".join(f"{'他' if x['who'] == 'user' else '你'}：{x['text']}" for x in m["before"]); jobs.append(dict(id=m["id"], text=f"日子：{m['date']}\n\n" + (f"前面的对话：\n{before}\n\n" if before else "") + f"他这句话：\n{m['text']}"))
    out = Path(__file__).resolve().parent / "work" / f"acts-{name}.jsonl"; jobs = jobs[:int(most)] if int(most) else jobs
    api.ask("gpt", RULES, jobs, out, 6000, "Play the agent the developer message describes, and reply with one JSON object only.", good=good); api.show(out)


if __name__ == "__main__": main(*sys.argv[1:])
