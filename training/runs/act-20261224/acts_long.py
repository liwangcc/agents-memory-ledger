"""acts.py, for a whole turn: GPT plays an agent without a memory that does what the message asks from its first tool call to its last, twelve at most.

    python acts_long.py <corpus dir with api.py and label.py> <set> <acts-<set>.jsonl of acts.py> [how many, 0 for all]       -> work/long-<set>.jsonl

Only the messages that acts.py wrote a call for."""
import json, sys
from pathlib import Path
import acts

RULES = acts.RULES.replace("写出你接下来最先做的几步工具调用，最多三步。", "把这件事从头做到尾，写出你这一轮的全部工具调用，按先后排，最多十二步。") \
    .replace("但三步里至少有一步是真的做那件事。", "接着把事情真的做完：该改的都改，改完该跑的跑、该看的看一眼，他要你提交、发布、通知谁，也做到那一步。") \
    .replace("- 他用什么语言，你就用什么语言写内容。", "- 步数照真实需要来，小事两三步就够，不要凑。看文件、搜索、看 `git status` 这些也照实写成单独的步骤。\n- 他用什么语言，你就用什么语言写内容。")
assert "最多三步" not in RULES and "十二步" in RULES and "凑" in RULES and "三步里" not in RULES


def good(text):
    got = json.loads(text[text.index("{"):text.rindex("}") + 1])
    return isinstance(got["calls"], list) and 0 < len(got["calls"]) <= 12 and all(isinstance(c.get("tool"), str) and isinstance(c.get("input"), str) for c in got["calls"])


def main(corpus, name, first, most="0"):
    sys.path.insert(0, corpus); import api, label
    some = {r["id"] for r in map(json.loads, Path(first).read_text(encoding="utf-8").splitlines()) if json.loads(r["text"][r["text"].index("{"):r["text"].rindex("}") + 1])["calls"]}; jobs = []
    for m in label.messages(name):
        if m["id"] not in some: continue
        before = "\n".join(f"{'他' if x['who'] == 'user' else '你'}：{x['text']}" for x in m["before"]); jobs.append(dict(id=m["id"], text=f"日子：{m['date']}\n\n" + (f"前面的对话：\n{before}\n\n" if before else "") + f"他这句话：\n{m['text']}"))
    out = Path(__file__).resolve().parent / "work" / f"long-{name}.jsonl"; jobs = jobs[:int(most)] if int(most) else jobs
    api.ask("gpt", RULES, jobs, out, 12000, "Play the agent the developer message describes, and reply with one JSON object only.", good=good); api.show(out)


if __name__ == "__main__": main(*sys.argv[1:])
