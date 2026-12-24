"""Twenty messages of a trial bank, drawn with a fixed seed, laid out to be read: python sheet.py <bank.jsonl> <out.md>"""
import json, random, sys
from pathlib import Path
rows = [json.loads(l) for l in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if l.strip()]
every = [(r, m) for r in rows for m in r["messages"]]; some = sorted(random.Random(20261224).sample(range(len(every)), 20))
GIVE = {"yes": "该给", "no": "不该给", "ctx": "要看上文才知道该给"}
HOW = dict(rule="照着做的规矩", answer="就是答案", clash="和他说的打架", tried="试过没用", cond="有条件", term="名字口径", chain="要顺着另一条才找得到", aspect="同一件事的另一面", other="同类的另一个", off="不相干", override="他当场改了", past="过去的事", said="他自己刚说了", plain="平常话，用不上")
out = [f"# GPT 试写稿抽样：{Path(sys.argv[1]).stem}，40 条里随机抽 20 条（固定种子 20261224）", "",
       "看两点：**像不像他真会打给 agent 的话**；**「该给 / 不该给」标得对不对**。人物、项目都是编的。", ""]
for n, at in enumerate(some, 1):
    r, m = every[at]; out += [f"## {n}. {r['id']} 第 {m['id']} 条", ""]
    for b in m["before"]: out += [f"> **{'他' if b['who'] == 'user' else 'agent'}**：{b['text']}".replace("\n", "\n> "), ">"]
    out += [f"**他这会儿打的：** {m['text']}".replace("\n", "  \n"), ""]
    facts = {f["id"]: f for f in r["facts"]}
    for l in m["labels"]: f = facts[l["fact"]]; out += [f"- **{GIVE.get(l['give'], l['give'])}**（{HOW.get(l['how'], l['how'])}）《{f['title']}》{f['text']}", f"  - 理由：{l['why']}"]
    out += [""]
Path(sys.argv[2]).write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n"); print(len(out), "lines", sum(map(len, out)), "characters")
