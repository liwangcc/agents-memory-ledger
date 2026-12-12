"""Post-hoc audit only. Never use answer tags or gold retrieval labels for choosing pointers."""

import calendar
import json
import re
import sys
from datetime import date
from pathlib import Path

from locomo_local import prepare
from shared_reader import OUT, source

months = {name.lower(): m for m, name in enumerate(calendar.month_name) if m}
month = "|".join(months)
day = r"(\d{1,2})(?:st|nd|rd|th)?"
mdy = re.compile(rf"\b({month})\s+{day},?\s+(\d{{4}})\b", re.IGNORECASE)
dmy = re.compile(rf"\b{day}\s+({month}),?\s+(\d{{4}})\b", re.IGNORECASE)


def one_day(question):
    matches = mdy.findall(question) + [(m, d, y) for d, m, y in dmy.findall(question)]
    if len(matches) != 1:
        return None
    m, d, y = matches[0]
    try:
        return date(int(y), months[m.lower()], int(d)).isoformat()
    except ValueError:
        return None


def choose(q, topics, bodies, ids):
    named = [t for t in topics if re.search(rf"\b{re.escape(t)}\b", q, re.IGNORECASE)]
    day = one_day(q)
    by_speaker = [k for k in ids if len(named) == 1 and bodies[k][11:].startswith(named[0] + ": ")]
    by_date = [k for k in ids if day and bodies[k].startswith(day + " ")]
    return {
        "first": ids[:1],
        "speaker": by_speaker[:1],
        "date": by_date[:1],
        "both": [k for k in by_date if k in by_speaker][:1],
    }


def audit(data):
    records = []
    for i, sample in enumerate(data):
        fx = prepare(sample)
        chat = sample["conversation"]
        speakers = [chat["speaker_a"], chat["speaker_b"]]
        facts = {f["id"]: f["content"] for f in fx["facts"]}
        retrieved = json.loads(Path(f"results/locomo-dated-{i}-ledger.json").read_bytes())["rows"]
        answered = json.loads((OUT / f"locomo-{i}-ledger.json").read_bytes())["rows"]
        for q, r, a in zip(fx["queries"], retrieved, answered, strict=True):
            assert q["id"] == r["qid"] == a["qid"]
            shown = set(r["shown"])
            # Only a rejected answer can trigger a read. Never exceed the five-note budget.
            ids = [k for k in r["pointers"] if k not in shown] if a["abstain"] and len(shown) < 5 else []
            picks = choose(q["text"], speakers, facts, ids)
            gold = set(q["gold"])
            for mode, added in picks.items():
                if added:
                    records.append(
                        {
                            "i": i,
                            "qid": q["id"],
                            "mode": mode,
                            "ref": added[0],
                            "cat": q["category"],
                            "valid": bool(gold),
                            "shown": r["shown"] + added,
                            "labeled": bool(gold & set(added)),
                            "hit": not bool(shown & gold) and bool(gold & set(added)),
                            "complete": bool(gold) and not (gold <= shown) and gold <= (shown | set(added)),
                        }
                    )
    return records


OPTIONS = {"first": "首个指针", "speaker": "同一说话者", "date": "同一日期", "both": "日期和说话者都匹配"}


def pointer_jobs(data):
    fixtures = [prepare(x) for x in data]
    facts = [{f["id"]: f["content"] for f in fx["facts"]} for fx in fixtures]
    for r in audit(data):
        i, j = r["i"], int(r["qid"])
        question = fixtures[i]["queries"][j]["text"]
        notes = "\n".join(facts[i][k] for k in r["shown"])
        prompt = f"Notes:\n{notes}\nQuestion: {question}"
        gold = None if r["cat"] == 5 else data[i]["qa"][j]["answer"]
        yield "pointer-" + r["mode"], f"{i}:{j}", prompt, gold


def report(data):
    from full_report import benchmark_f1, qa_data

    rows = audit(data)
    extra = qa_data(pointer_jobs(data))
    old = {}
    for i in range(10):
        answers = json.loads((OUT / f"locomo-{i}-ledger.json").read_bytes())["rows"]
        for a in answers:
            old[i, a["qid"]] = a
    for r in rows:
        i, j = r["i"], r["qid"]
        new = extra["pointer-" + r["mode"], f"{i}:{j}"]
        base = old[i, j]
        assert base["abstain"] and new["finish"] == "stop"
        r["now_answered"] = not new["abstain"]
        r["prompt"] = new["usage"]["prompt_tokens"]
        if r["cat"] != 5:
            gold = str(data[i]["qa"][int(j)]["answer"])
            r["delta"] = new["f1"] - base["f1"]
            r["upstream_delta"] = benchmark_f1(new["answer"], gold, r["cat"]) - benchmark_f1(
                base["answer"], gold, r["cat"]
            )
    (OUT / "pointer-diagnostics.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf8")
    lines = [
        "# 拒答后读取一条指针",
        "",
        "LoCoMo 事后诊断，使用已经看过的对话设计条件。只有原读者严格拒答、已给正文不足 5 条且有符合条件的指针时，才追加其中第一条。保留原顺序，使用同一模型、同一指令重新独立作答。不传上次回答。未使用标签挑选指针。后续统计将无完整来源的 13 道可答题计入读者指标，跳过证据评分。",
        "",
        "同一说话者要求问题只点名双方中的一个，且指向该人的发言。同一日期要求问题恰有一个英文完整年月日，且与发言会话日期相同。没有把月份自动推成特定一天。",
        "",
    ]
    for start in (0, 1):
        n = sum("f1" in a for (i, _), a in old.items() if i >= start)
        lines.extend(
            [
                "## " + ("新增 9 段" if start else "全部 10 段"),
                "",
                "|读取条件|重答次数|可答改为作答|可答 F1 上升|新增命中|新增找齐|对抗重答|对抗改为作答|总体 F1 变化|上游 F1 变化|每次重答输入 tokens|",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for mode, label in OPTIONS.items():
            g = [r for r in rows if r["mode"] == mode and r["i"] >= start]
            pos = [r for r in g if r["cat"] != 5]
            neg = [r for r in g if r["cat"] == 5]
            fields = [
                label,
                len(g),
                sum(r["now_answered"] for r in pos),
                sum(r["delta"] > 0 for r in pos),
                sum(r["hit"] for r in pos),
                sum(r["complete"] for r in pos),
                len(neg),
                sum(r["now_answered"] for r in neg),
                f"{100 * sum(r['delta'] for r in pos) / n:+.2f}",
                f"{100 * sum(r['upstream_delta'] for r in pos) / n:+.2f}",
                round(sum(r["prompt"] for r in g) / max(1, len(g)), 1),
            ]
            lines.append("|" + "|".join(map(str, fields)) + "|")
        lines.append("")
    lines.extend(
        [
            "F1 变化按整个范围的可答题求均值，单位为分。答案有字词重合也可能不正确。对抗改为作答指不再严格返回 UNKNOWN，不能据此认定给出了错误事实。重答输入为整次第二请求的模型用量，包含指令、原笔记、追加的发言和问题。四个条件有重叠，各自独立对照原结果，不能相加。",
            "",
            f"共 {len(rows)} 份重答回执，按请求摘要去重为 {len({a['key'] for a in extra.values()})} 个输入。逐题分支见 [pointer-diagnostics.json](pointer-diagnostics.json)。",
        ]
    )
    (OUT / "pointer-diagnostics.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines[8:13]))


if __name__ == "__main__":
    report(source(sys.argv[1]))
