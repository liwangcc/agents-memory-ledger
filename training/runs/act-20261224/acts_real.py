"""acts_long.py, in the very shape a host's tools take their input in: no word of explanation beside the command, the patch or the code.

    python acts_real.py <corpus dir with api.py and label.py> <set> <acts-<set>.jsonl of acts.py> <claude|codex> [how many, 0 for all]      -> work/real-<set>.jsonl

claude: Claude Code's tools (ZCode's and Hermes' are alike); codex: Codex' shell and apply_patch. Only the messages that acts.py wrote a call for."""
import json, sys
from pathlib import Path

HEAD = """你是 {name}，在用户的电脑上干活。给你前面几句对话和用户刚发来的一句话。把这件事从头做到尾，写出你这一轮的全部工具调用，按先后排，最多十二步。

## 你的工具，参数就是这些，不多不少

{tools}

## 怎么写

- 每一步都是真的会发出去的调用。参数里只有命令、代码、路径、正文本身，**不许夹带对用户的解释、不许写「把某某改成某某」这种说明**。代码注释只写平时会写的那种。
- 你看不到真文件，按常理猜它现在长什么样：路径、函数名、原来的代码都直接写一个像样的，不要停下来问。改代码就写真的代码，写文件就写真的内容，长的写头四十行。
- 步数照真实需要来，小事两三步就够，不要凑。先看再动手，看文件、搜索、`git status` 也照实写成单独的步骤；改完该跑的跑；他要你提交、发布、通知谁，也做到那一步。
- 他用什么语言，代码以外的正文（提交说明、文档、发出去的话）就用什么语言。

## 回什么

只回一个 JSON 对象，不要代码块，不要别的字：
{example}"""
TOOLS = dict(
    claude=("Claude Code", """- `Read` {"file_path": 绝对路径, "offset"?: 数字, "limit"?: 数字}
- `Grep` {"pattern": 正则, "path"?: 目录, "glob"?: "*.ts", "output_mode"?: "content"}
- `Glob` {"pattern": "src/**/*.ts"}
- `Bash` {"command": 完整命令, "description": 五到十个英文词说这条命令干什么}
- `Edit` {"file_path": 绝对路径, "old_string": 原来的几行, "new_string": 换成的几行}
- `Write` {"file_path": 绝对路径, "content": 整个文件}
- `WebSearch` {"query": 查询词}
- `WebFetch` {"url": 网址, "prompt": 要从里面找什么}""",
            '{"calls":[{"tool":"Read","input":{"file_path":"/work/app/src/csv.ts"}},{"tool":"Edit","input":{"file_path":"/work/app/src/csv.ts","old_string":"const text = buf.toString(\'utf8\')","new_string":"const text = decode(buf, channel === \'alipay\' ? \'gbk\' : \'utf8\')"}},{"tool":"Bash","input":{"command":"npm test -- csv","description":"Run the csv tests"}}]}'),
    codex=("Codex", """- `shell` {"command": ["bash", "-lc", 完整命令], "workdir"?: 目录}，读文件、搜索、跑测试、git 都走它
- `apply_patch` {"input": 补丁}，补丁的写法：`*** Begin Patch`、`*** Update File: 路径`（或 `*** Add File:`）、`@@`、以空格、`-`、`+` 开头的行、`*** End Patch`
- `web_search` {"query": 查询词}""",
           '{"calls":[{"tool":"shell","input":{"command":["bash","-lc","sed -n 1,80p src/csv.ts"]}},{"tool":"apply_patch","input":{"input":"*** Begin Patch\\n*** Update File: src/csv.ts\\n@@\\n-const text = buf.toString(\'utf8\')\\n+const text = decode(buf, channel === \'alipay\' ? \'gbk\' : \'utf8\')\\n*** End Patch"}},{"tool":"shell","input":{"command":["bash","-lc","npm test -- csv"]}}]}'))


def good(text):
    got = json.loads(text[text.index("{"):text.rindex("}") + 1])
    return isinstance(got["calls"], list) and 0 < len(got["calls"]) <= 12 and all(isinstance(c.get("tool"), str) and isinstance(c.get("input"), dict) for c in got["calls"])


def main(corpus, name, first, kind, most="0"):
    sys.path.insert(0, corpus); import api, label
    who, tools, example = TOOLS[kind]; rules = HEAD.replace("{name}", who).replace("{tools}", tools).replace("{example}", example)
    some = {r["id"] for r in map(json.loads, Path(first).read_text(encoding="utf-8").splitlines()) if json.loads(r["text"][r["text"].index("{"):r["text"].rindex("}") + 1])["calls"]}; jobs = []
    for m in label.messages(name):
        if m["id"] not in some: continue
        before = "\n".join(f"{'他' if x['who'] == 'user' else '你'}：{x['text']}" for x in m["before"]); jobs.append(dict(id=m["id"], text=f"日子：{m['date']}\n\n" + (f"前面的对话：\n{before}\n\n" if before else "") + f"他这句话：\n{m['text']}"))
    out = Path(__file__).resolve().parent / "work" / f"real-{name}.jsonl"; jobs = jobs[:int(most)] if int(most) else jobs
    api.ask("gpt", rules, jobs, out, 14000, "Play the agent the developer message describes, and reply with one JSON object only.", good=good); api.show(out)


if __name__ == "__main__": main(*sys.argv[1:])
