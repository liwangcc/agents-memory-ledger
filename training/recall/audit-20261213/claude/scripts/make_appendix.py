"""把争议对整理成可读的附录 appendix-disagreements.md，并把复核结论的计数并入 statistics.json。"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "scripts"))
from compare import pairs  # noqa: E402

KIND = {"d": "直接问", "m": "一问两条", "i": "换说法问", "t": "任务", "s": "闲聊", "u": "库里没有答案"}


def main():
    rows = list(pairs())
    reasons = json.loads((HERE / "reasons.json").read_text(encoding="utf-8"))
    verdicts = json.loads((HERE / "adjudication.json").read_text(encoding="utf-8"))
    messages = defaultdict(list)
    for r in rows:
        messages[(r["library"], r["message_index"])].append(r)

    def block(r):
        key = f"{r['library']}/{r['message_index']}/{r['fact_id']}"
        lines = [f"- **{key}**（{KIND[r['kind']]}；原标 {r['original']}，独立判断 {r['review']}；该消息原标目标 {r['wanted'] or '无'}）",
                 f"  - 问题：{r['query']}", f"  - 事实：{r['fact']}",
                 f"  - 关键词：{', '.join(r['keywords'])}", f"  - 判断依据：{reasons.get(key) or r['note']}"]
        if key in verdicts:
            lines.append(f"  - 看到原标后的复核：{verdicts[key]['verdict']}。{verdicts[key]['comment']}")
        return "\n".join(lines)

    def section(title, selected):
        return [f"## {title}（{len(selected)} 对）", ""] + [block(r) for r in selected] + [""]

    out = ["# 附录：全部争议对", "",
           "由 `scripts/make_appendix.py` 从冻结的 `independent.jsonl`、原始标签、`reasons.json` 和 `adjudication.json` 生成。"
           "编号格式为 库/消息零基索引/事实编号。", ""]
    out += section("一、原标 NO，独立判断 YES", [r for r in rows if (r["original"], r["review"]) == ("NO", "YES")])
    out += section("二、原标 YES，独立判断 NO", [r for r in rows if (r["original"], r["review"]) == ("YES", "NO")])
    out += section("三（甲）、独立判断 UNCERTAIN，原标 YES", [r for r in rows if (r["original"], r["review"]) == ("YES", "UNCERTAIN")])
    for kind in "tidmu":
        out += section(f"三（乙）、独立判断 UNCERTAIN，原标 NO：{KIND[kind]}",
                       [r for r in rows if (r["original"], r["review"]) == ("NO", "UNCERTAIN") and r["kind"] == kind])

    out += ["## 四、一问多条：原标已有目标，独立判断认为还有其他适用事实的消息", "",
            "只列原标至少有一个目标的消息。“另判 YES”是原标 NO 而独立判断 YES 的事实，“另判 UNCERTAIN”同理。", ""]
    multi = 0
    for (lib, idx), v in sorted(messages.items()):
        wanted = set(v[0]["wanted"])
        extra_yes = [r["fact_id"] for r in v if r["review"] == "YES" and r["fact_id"] not in wanted]
        extra_unc = [r["fact_id"] for r in v if r["review"] == "UNCERTAIN" and r["fact_id"] not in wanted]
        if wanted and (extra_yes or extra_unc):
            multi += 1
            out.append(f"- {lib}/{idx}（{KIND[v[0]['kind']]}）原标 {sorted(wanted, key=lambda x: int(x[1:]))}；"
                       f"另判 YES {extra_yes or '无'}；另判 UNCERTAIN {extra_unc or '无'}｜{v[0]['query']}")
    out.append("")

    out += ["## 五、关键词：问题里的原话只出现在关键词、不出现在事实正文的正例", "",
            "这是脚本按字面找出的清单，用来说明关键词和问题的措辞同源；是否成问题见报告正文。", ""]
    bridge = 0
    for r in rows:
        if r["original"] != "YES":
            continue
        q, body = r["query"].casefold(), r["fact"].casefold()
        hits = [k for k in r["keywords"] if len(k) >= 2 and k.casefold() in q and k.casefold() not in body]
        if hits:
            bridge += 1
            out.append(f"- {r['library']}/{r['message_index']}/{r['fact_id']} 关键词 {hits}｜{r['query']}｜{r['fact'][:40]}")
    out.append("")

    out += ["## 六、标注与产品需求或提示词冲突：盲审时标了 [冲突] 的对", ""]
    out += [block(r) for r in rows if "[冲突]" in r["note"]]
    (HERE / "appendix-disagreements.md").write_text("\n".join(out) + "\n", encoding="utf-8")

    path = HERE / "statistics.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["adjudication"] = dict(
        verdicts=dict(Counter(v["verdict"] for k, v in verdicts.items() if not k.startswith("_"))),
        messages_with_extra_applicable_facts=multi, positives_with_keyword_only_bridge=bridge)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(data["adjudication"], ensure_ascii=False))


if __name__ == "__main__":
    main()
