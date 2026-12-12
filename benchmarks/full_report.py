"""Validate public benchmark receipts and reproduce tables without remote calls."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median

from lme_cases import cases
from locomo_local import prepare
from locomo_reader import score
from shared_reader import MODEL, MODES, OUT, judge_jobs, key, lme_jobs, locomo_jobs, source

NAMES = dict(zip(MODES, ("Ledger", "Hindsight-local", "Mem0-plus", "Mem0", "Claude-Mem"), strict=True))
TYPES = {1: "多跳", 2: "时间", 3: "开放域", 4: "单跳"}
LOC = "locomo"
LME = "lme"
LED, HIND, PLUS, BASE, CLAUDE = MODES


def benchmark_f1(prediction, gold, cat):
    """Answerable part of snap-research/locomo task_eval/evaluation.py (8e3be5d5...)."""
    import string

    import regex
    from nltk.stem import PorterStemmer

    stemmer = PorterStemmer()

    def bag(text):
        raw = text.lower().translate(str.maketrans("", "", string.punctuation))
        words = regex.sub(r"\b(a|an|the|and)\b", " ", raw).split()
        return Counter(stemmer.stem(w) for w in words)

    def overlap(a, b):
        x, y = bag(a), bag(b)
        common = (x & y).total()
        return 2 * common / (x.total() + y.total()) if common else 0.0

    if cat == 1:
        return mean(max(overlap(p, g) for p in prediction.split(",")) for g in gold.split(","))
    return overlap(prediction, gold.split(";")[0] if cat == 3 else gold)


def qa_data(jobs, judge=False):
    files, results = {}, {}
    for name, qid, prompt, gold in jobs:
        if name not in files:
            payload = json.loads((OUT / (name + ".json")).read_bytes())
            assert payload["model"] == MODEL
            files[name] = {r["qid"]: r for r in payload["rows"]}
            assert len(files[name]) == len(payload["rows"])
        row = files[name].pop(qid)
        assert row["key"] == key(prompt, judge) and row["finish"] in ("stop", "length")
        val = row["answer"].strip().upper().rstrip(".!")
        if judge:
            assert val in ("YES", "NO") and (val == "YES") == row["correct"]
        else:
            assert (val == "UNKNOWN") == row["abstain"]
            assert (gold is None) == ("f1" not in row)
            if gold is not None:
                assert row["f1"] == score(row["answer"], gold)
        results[name, qid] = row
    assert not any(files.values())
    return results


def record(mode, task, i, question, evidence, qa, facts, gold, cat, latest=None, grade=None):
    shown = evidence["shown"]
    assert all(k in facts for k in shown) and len(set(shown)) == len(shown) <= 5
    assert evidence["ms"] >= 0
    ranked = [k.split("P")[0] for k in shown] if task == LME else shown
    selected = set(ranked) & set(gold)
    assert (cat == 5) == ("f1" not in qa)
    row = {
        "task": task,
        "index": i,
        "qid": qa["qid"],
        "mode": mode,
        "cat": cat,
        "question": question,
        "gold": gold,
        "shown": shown,
        "ranked": ranked,
        "total": len(shown),
        "matched": len(selected),
        "hit": int(bool(selected)),
        "complete": int(bool(gold) and len(selected) == len(gold)),
        "latest": int(latest in ranked),
        "elapsed": evidence["ms"],
        "refused": int(qa["abstain"]),
        "f1": qa.get("f1"),
        "correct": int(grade["correct"]) if grade else None,
        "prompt": qa["usage"]["prompt_tokens"],
        "output": qa["usage"]["completion_tokens"],
        "clipped": int(qa["finish"] == "length"),
        "digest": qa["key"],
        "prediction": qa["answer"],
        "text": "\n".join(facts[k] for k in shown),
        "prefix": ["\n".join(facts[k] for k in shown[:n]) for n in range(1, len(shown) + 1)],
        "extra": evidence.get("tail", []),
        "pointers": evidence.get("pointers", []),
    }
    if mode == LED and task == LOC:
        row["uncapped"] = "\n".join(facts[k] for k in shown + row["extra"])
    return row


ALL_LOC = MODES + ("bge", "none")


def all_rows(args):
    d = source(args.data)
    assert len(d) == 10 and sum(len(x["qa"]) for x in d) == 1986
    answers = qa_data(locomo_jobs(d, ALL_LOC))
    assert len(answers) == 13902
    out = []
    for i, sample in enumerate(d):
        fixture = prepare(sample)
        facts = {f["id"]: f["content"] for f in fixture["facts"]}
        assert len(facts) == len(fixture["facts"])
        for m in ALL_LOC:
            name = "ledger" if m == "none" else m
            rows = json.loads(Path(f"results/locomo-dated-{i}-{name}.json").read_bytes())["rows"]
            for r, q in zip(rows, fixture["queries"], strict=True):
                if m == "none":
                    r = {"shown": [], "ms": 0}
                ans = answers[f"locomo-{i}-{m}", q["id"]]
                out.append(record(m, LOC, i, q["text"], r, ans, facts, q["gold"], q["category"]))
                if q["category"] != 5:
                    gold = str(sample["qa"][int(q["id"])]["answer"])
                    out[-1]["upstream"] = benchmark_f1(ans["answer"], gold, q["category"])
    items = cases(args.lme)
    assert len(items) == len({c["qid"] for c in items}) == 102
    assert all(any(k.startswith(ref + "P") for k in c["facts"]) for c in items for ref in c["refs"])
    answers = qa_data(lme_jobs(items))
    grades = qa_data(judge_jobs(items, args.judge), judge=True)
    assert len(answers) == len(grades) == 510
    for m in MODES:
        rows = (OUT / f"lme-{m}.jsonl").read_bytes().splitlines()
        for i, (line, c) in enumerate(zip(rows, items, strict=True)):
            r = json.loads(line)
            ans = answers[f"lme-qa-{m}", c["qid"]]
            grade = grades[f"lme-grade-{m}", c["qid"]]
            gold = [] if c["abstain"] else c["refs"]
            out.append(
                record(
                    m,
                    LME,
                    i,
                    c["q"],
                    r,
                    ans,
                    c["facts"],
                    gold,
                    5 if c["abstain"] else 6,
                    None if c["abstain"] else c["latest"],
                    grade,
                )
            )
    revision = json.loads((OUT / "lme-revision-control.json").read_bytes())
    eligible = {
        c["qid"]: c
        for c in items
        if (not c["abstain"] and len(c["refs"]) == 2 and all(k + "P1" not in c["facts"] for k in c["refs"]))
    }
    assert len(revision) == 60 and {r["qid"] for r in revision} == set(eligible)
    for r in revision:
        assert {r["old"], r["new"]} == set(eligible[r["qid"]]["refs"])
        assert r["new"] == eligible[r["qid"]]["latest"]
        assert r["revision_advanced"] and r["latest_visible"] and r["stale_code"] == "changed"
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.tokenizer / "tokenizer.json"))
    unique = list(dict.fromkeys(t for r in out for t in (r["text"], r.get("uncapped", ""), *r["prefix"])))
    lengths = {}
    for idx in range(0, len(unique), 128):
        group = unique[idx : idx + 128]
        lengths.update(
            {t: len(item.ids) for t, item in zip(group, tok.encode_batch(group, add_special_tokens=False), strict=True)}
        )
    for r in out:
        r["tokens"] = lengths[r.pop("text")]
        r["budget"] = [lengths[t] for t in r.pop("prefix")]
        if "uncapped" in r:
            r["uncapped_tokens"] = lengths[r.pop("uncapped")]
    assert len(out) == 14412
    for m in ALL_LOC:
        old = json.loads(Path(f"results/locomo-dated-0-{m}-qa.json").read_bytes())
        rows = [r for r in out if r["task"] == LOC and r["index"] == 0 and r["mode"] == m]
        assert all(r["tokens"] == o["tokens"] for r, o in zip(rows, old, strict=True))
    return out


def pct(x, y):
    return round(100 * x / y, 2) if y else None


def aggregate(rows):
    pos = [x for x in rows if x["cat"] != 5]
    valid = [x for x in rows if x["gold"]]
    neg = [x for x in rows if x["cat"] == 5]
    count = lambda field, items: sum(x[field] for x in items)
    times = sorted(r["elapsed"] for r in rows)
    matches = count("matched", valid)
    returned = count("total", valid)
    result = {
        "n": len(rows),
        "valid": len(valid),
        "pos": len(pos),
        "neg": len(neg),
        "hits": count("hit", valid),
        "all": count("complete", valid),
        "refs": matches,
        "bodies": returned,
        "other": returned - matches,
        "precision": pct(matches, returned),
        "hit_pct": pct(count("hit", valid), len(valid)),
        "recall": pct(matches, sum(len(x["gold"]) for x in valid)),
        "mean_bodies": round(mean(x["total"] for x in rows), 2),
        "first": sum(bool(set(x["ranked"][:1]) & set(x["gold"])) for x in valid),
        "third": sum(bool(set(x["ranked"][:3]) & set(x["gold"])) for x in valid),
        "f1": round(mean(x["f1"] for x in pos) * 100, 2) if pos else None,
        "refuse": count("refused", neg),
        "refuse_pct": pct(count("refused", neg), len(neg)),
        "wrong_refuse": count("refused", pos),
        "pos_empty": sum(not x["total"] for x in pos),
        "neg_hits": sum(bool(x["total"]) for x in neg),
        "neg_full": sum(x["total"] == 5 for x in neg),
        "tokens": round(mean(x["tokens"] for x in rows), 1),
        "prompt": round(mean(x["prompt"] for x in rows), 1),
        "p50": round(median(times), 1),
        "p95": round(times[math.ceil(0.95 * len(rows)) - 1], 1),
        "trunc": count("clipped", rows),
    }
    for limit in (128, 192, 256, 384):
        capped = [(x, next((i for i, n in enumerate(x["budget"]) if n > limit), x["total"])) for x in valid]
        result[f"hits{limit}"] = sum(bool(set(x["ranked"][:k]) & set(x["gold"])) for x, k in capped)
        result[f"all{limit}"] = sum(set(x["gold"]) <= set(x["ranked"][:k]) for x, k in capped)
    if rows[0]["task"] == LOC:
        result["upstream"] = round(100 * mean(x["upstream"] for x in pos), 2)
    if rows[0]["task"] == LME:
        result.update(
            latest=count("latest", valid),
            qa_pass=count("correct", pos),
            abs_pass=count("correct", neg),
            both=count("correct", rows),
            wrong_new=sum(x["latest"] and not x["correct"] for x in valid),
            old_only=sum(x["hit"] and not x["latest"] for x in valid),
            false_refuse_new=sum(x["latest"] and x["refused"] for x in valid),
        )
    elif rows[0]["mode"] == LED:
        misses = [x for x in valid if not x["hit"]]

        def near(x):
            for k in x["gold"]:
                a, t = k.split(":")
                if any(f"{a}:{int(t) + delta}" in x["shown"] for delta in (-1, 1)):
                    return True
            return False

        result.update(
            misses=len(misses),
            tail_hits=sum(bool(set(x["extra"]) & set(x["gold"])) for x in misses),
            pointer_hits=sum(bool(set(x["pointers"]) & set(x["gold"])) for x in misses),
            adjacent=sum(near(x) for x in misses),
            empty_misses=sum(not x["shown"] for x in misses),
            tails=sum(bool(x["extra"]) for x in rows),
            uncapped_tokens=round(mean(x["uncapped_tokens"] for x in rows), 1),
        )
    return result


def paired(a, b):
    assert all(
        x["qid"] == y["qid"] and x["index"] == y["index"] and x["gold"] == y["gold"] for x, y in zip(a, b, strict=True)
    )
    valid = [(x, y) for x, y in zip(a, b) if x["gold"]]
    limited = [(x, y, y["ranked"][: x["total"]]) for x, y in valid]
    hits = sum(bool(set(z) & set(y["gold"])) for x, y, z in limited)
    matched = sum(len(set(z) & set(y["gold"])) for x, y, z in limited)
    n = sum(len(z) for x, y, z in limited)
    pos = [(x, y) for x, y in zip(a, b) if x["cat"] != 5]
    neg = [(x, y) for x, y in zip(a, b) if x["cat"] == 5]
    return {
        "same_n": hits,
        "same_all": sum(set(y["gold"]) <= set(z) for x, y, z in limited),
        "same_refs": matched,
        "same_bodies": n,
        "same_prec": pct(matched, n),
        "extra_hit": sum(y["hit"] for x, y in valid) - hits,
        "ledger_only": sum(x["hit"] > y["hit"] for x, y in valid),
        "peer_only": sum(x["hit"] < y["hit"] for x, y in valid),
        "ledger_qa_better": sum(x["f1"] > y["f1"] for x, y in pos),
        "peer_qa_better": sum(x["f1"] < y["f1"] for x, y in pos),
        "ledger_only_refuse": sum(x["refused"] > y["refused"] for x, y in neg),
        "peer_only_refuse": sum(x["refused"] < y["refused"] for x, y in neg),
    }


def section(rows):
    modes = MODES if rows[0]["task"] == LME else ALL_LOC
    grouped = {m: [x for x in rows if x["mode"] == m] for m in modes}
    return {m: aggregate(sub) | paired(grouped[LED], sub) for m, sub in grouped.items()}


def summarize(rows):
    def subset(task=LOC, indices=range(10), cats=range(1, 6)):
        return [r for r in rows if r["task"] == task and r["index"] in indices and r["cat"] in cats]

    summary = {
        "all": section(subset()),
        "new": section(subset(indices=range(1, 10))),
        "pilot": section(subset(indices=[0])),
        "lme": section(subset(LME, range(102), [5, 6])),
    }
    for c in TYPES:
        summary[f"type{c}"] = section(subset(cats=[c]))
        summary[f"new{c}"] = section(subset(indices=range(1, 10), cats=[c]))
    for i in range(10):
        summary[f"conv{i}"] = section(subset(indices=[i]))
    assert (summary["all"][LED]["valid"], summary["all"][LED]["pos"], summary["all"][LED]["neg"]) == (1527, 1540, 446)
    assert (summary["lme"][LED]["valid"], summary["lme"][LED]["neg"]) == (72, 30)
    return summary


def publish(s, rows):
    lines = [
        "# 本地记忆横评逐项数据",
        "",
        "以下为五条本地检索路径在相同输入和读者下的实测值。先看[结论和边界](README.md)，再用[逐题表](queries.csv)或[指标明细](metrics.json)核查。",
        "",
        "## LoCoMo",
        "",
        "命中指至少一条标注证据，找齐指全部标注证据。检索分母只用全部标注均能定位、且有证据的非对抗题。F1 为所有可答题的词级 F1 均值，范围 0 到 100。拒答只认 UNKNOWN，忽略大小写和末尾的英文句号、感叹号。误拒是对可答题返回 UNKNOWN。",
        "",
    ]

    def table(header, content):
        lines.extend(["|" + "|".join(header) + "|", "|" + "|".join(["---"] * len(header)) + "|"])
        for row in content:
            lines.append("|" + "|".join(str(v) for v in row) + "|")
        lines.append("")

    def fields(section, names):
        return [[NAMES[m], *[s[section][m][k] for k in names.split()]] for m in MODES]

    lines.extend(["### 读者基线（全部 10 段）", ""])
    table(
        ["路径", "命中", "找齐", "F1", "上游 F1", "对抗拒答", "可答误拒", "正文 tokens", "检索 P50 / ms", "P95 / ms"],
        [
            [
                name,
                *[
                    s["all"][m][k]
                    for k in ("hits", "all", "f1", "upstream", "refuse", "wrong_refuse", "tokens", "p50", "p95")
                ],
            ]
            for m, name in [("none", "空正文"), ("bge", "BGE-M3 余弦前五")]
        ],
    )
    base = [x for x in rows if x["task"] == LOC and x["mode"] == BASE]
    bge = [x for x in rows if x["task"] == LOC and x["mode"] == "bge"]
    eq = sum(x["digest"] == y["digest"] for x, y in zip(base, bge, strict=True))
    lines.extend(
        [
            f"基础 Mem0 与裸 BGE 有 {eq:,}/1,986 题的读者输入逐字相同，复用相同输出。空正文沿用相同指令和原题，测量没有证据时读者的行为。",
            "",
        ]
    )

    lines.extend(
        [
            "上游 F1 复算 LoCoMo 公开代码对可答题的规则，包含词干、去冠词及 and、多跳按逗号分项取最佳匹配、开放域截取首个分号前内容。其余 F1 沿用先导段的小写单词多重集算法。两套都不把对抗题混入均值。",
            "",
        ]
    )
    for label, title in [("all", "全部 10 段"), ("new", "新增 9 段，索引 1–9"), ("pilot", "先导段，索引 0")]:
        a = s[label][LED]
        ng, np, nn = a["valid"], a["pos"], a["neg"]
        lines.extend([f"### {title}", "", f"共 {a['n']} 题，其中证据题 {ng}，可答题 {np}，对抗题 {nn}。", ""])
        table(
            [
                "检索路径",
                "命中",
                "找齐",
                "证据精确率 %",
                "证据召回率 %",
                "F1",
                "上游 F1",
                "对抗拒答",
                "可答误拒",
                "正文 tokens",
            ],
            fields(label, "hits all precision recall f1 upstream refuse wrong_refuse tokens"),
        )
        table(
            [
                "检索路径",
                "对抗有正文",
                "对抗给满 5 条",
                "可答无正文",
                "平均正文条数",
                "完整输入 tokens",
                "检索 P50 / ms",
                "P95 / ms",
                "输出截断",
            ],
            fields(label, "neg_hits neg_full pos_empty mean_bodies prompt p50 p95 trunc"),
        )
        table(
            [
                "路径",
                "首条命中",
                "前 3 命中",
                "前 5 命中",
                "等条数命中",
                "等条数找齐",
                "等条数标注条数",
                "等条数总条数",
                "等条数精确率 %",
            ],
            fields(label, "first third hits same_n same_all same_refs same_bodies same_prec"),
        )
        table(
            ["按正文上限截取", "128 tokens", "192 tokens", "256 tokens", "384 tokens"],
            [
                [NAMES[m], *[f"{s[label][m][f'hits{k}']} / {s[label][m][f'all{k}']}" for k in (128, 192, 256, 384)]]
                for m in MODES
            ],
        )
        table(
            [
                "对手",
                "仅 Ledger 命中",
                "仅对手命中",
                "Ledger F1 更高",
                "对手 F1 更高",
                "仅 Ledger 对抗拒答",
                "仅对手对抗拒答",
            ],
            fields(label, "ledger_only peer_only ledger_qa_better peer_qa_better ledger_only_refuse peer_only_refuse")[
                1:
            ],
        )
        lines.extend(
            [
                f"Ledger 零命中的 {a['misses']} 题中，{a['empty_misses']} 题没有正文，{a['tail_hits']} 题有标注在第五条之后，{a['pointer_hits']} 题有标注在指针里，{a['adjacent']} 题有标注紧邻某条已给正文（同会话前后各一轮）。各项可重合。共 {a['tails']} 题有额外正文，计入第六条及后续正文后，平均正文为 {a['uncapped_tokens']} tokens，仍不含指针、标题等包装。",
                "",
            ]
        )
    lines.extend(
        [
            "等条数按每题 Ledger 实际展示的条数截取各组开头，保留原排序，无法补足的保持原样。它衡量同样条数下谁找得准，不能推断重新答题的得分。正文更长时仍可能占用更多 tokens。",
            "",
            "按正文上限截取的每格为命中 / 找齐。逐条累加到第一条放不下时停止，不切开句子，也不跳过长记录。所有预算复算仅改变送入统计的来源列表，未重跑读者。",
            "",
            "### 题型差异",
            "",
            "每格依次为命中题数 / 找齐题数 / 答案 F1。",
            "",
        ]
    )
    for prefix, title in [("type", "全部"), ("new", "新增")]:

        def fmt(a):
            return f"{a['hits']} / {a['all']} / {a['f1']:.2f}"

        table(
            [title + "（证据题，答案题）"] + list(NAMES.values()),
            [
                [f"{TYPES[c]}（{s[prefix + str(c)][LED]['valid']}，{s[prefix + str(c)][LED]['pos']}）"]
                + [fmt(s[prefix + str(c)][m]) for m in MODES]
                for c in TYPES
            ],
        )
    lines.extend(["### 每段对话", "", "每格依次为命中题数 / 找齐题数 / 答案 F1。各段题数不同，总表按题汇总。", ""])
    table(
        ["索引（证据题，答案题）"] + list(NAMES.values()),
        [
            [f"{i}（{s['conv' + str(i)][LED]['valid']}，{s['conv' + str(i)][LED]['pos']}）"]
            + [fmt(s["conv" + str(i)][m]) for m in MODES]
            for i in range(10)
        ],
    )

    def wtl(m, field):
        delta = [s[f"conv{i}"][LED][field] - s[f"conv{i}"][m][field] for i in range(1, 10)]
        return f"{sum(d > 0 for d in delta)} / {delta.count(0)} / {sum(d < 0 for d in delta)}"

    lines.extend(["新增 9 段逐段比较，依次为 Ledger 胜 / 平 / 负。F1 和精确率以保留两位小数的数值计。", ""])
    table(
        ["对手", "命中", "找齐", "F1", "精确率", "对抗拒答"],
        [[NAMES[m], *[wtl(m, k) for k in ("hits", "all", "f1", "precision", "refuse")]] for m in MODES[1:]],
    )
    lines.extend(
        [
            "## LongMemEval-S 目标子集",
            "",
            "更新题 72 道，拒答题 30 道。最新取带标记的用户发言中日期最晚的一轮，同一会话按发言顺序。找齐和最新都是来源覆盖，命中分块不保证覆盖答案所在文字。判对采用上游提示词和同一 DeepSeek，严格拒答独立统计。",
            "",
        ]
    )
    table(
        ["路径", "命中", "找齐", "最新", "仅旧", "已取最新仍判错", "更新判对", "更新 F1", "可答误拒"],
        fields("lme", "hits all latest old_only wrong_new qa_pass f1 wrong_refuse"),
    )
    table(
        [
            "路径",
            "拒答有正文",
            "拒答给满 5 条",
            "严格拒答",
            "判对拒答",
            "平均正文 tokens",
            "完整输入 tokens",
            "检索 P50 / ms",
            "P95 / ms",
            "输出截断",
        ],
        fields("lme", "neg_hits neg_full refuse abs_pass tokens prompt p50 p95 trunc"),
    )
    lines.extend(
        [
            "## 统计说明",
            "",
            "- 精确率分母为证据题实际展示的正文条数，分子为命中的标注条数。召回率分母为证据题全部标注条数。未被标注的正文可能有用，不能据此统计错误规则。",
            "- 正文 tokens 用 Qwen2.5 分词器对展示内容按换行连接后独立计数。完整输入 tokens 来自 DeepSeek 返回值，含系统指令和问题，两列分词器不同。",
            "- 五组均只用实际返回顺序的前五条，截断数指读者生成触顶。检索延迟不含建库、远程读者和裁判。测量路径与预热不同，参考方法见报告。",
            "",
        ]
    )
    for task, name in ((LOC, "LoCoMo"), (LME, "LongMemEval-S")):
        part = [x for x in rows if x["task"] == task]
        uniq = {x["digest"]: x for x in part}
        lines.append(
            f"- {name} 有 {len(part):,} 份问答结果，{len(uniq):,} 份不同输入。按输入去重后的读者用量为 {sum(x['prompt'] for x in uniq.values()):,} 输入 tokens、{sum(x['output'] for x in uniq.values()):,} 输出 tokens。"
        )
    grades = {
        r["key"]: r["usage"] for m in MODES for r in json.loads((OUT / f"lme-grade-{m}.json").read_bytes())["rows"]
    }
    lines.append(
        f"- 更新与拒答的 510 份判分对应 {len(grades)} 份不同输入，判分共用 {sum(r['prompt_tokens'] for r in grades.values()):,} 输入 tokens、{sum(r['completion_tokens'] for r in grades.values()):,} 输出 tokens。上述主实验计数不含另列的指针重答。"
    )
    (OUT / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    (OUT / "metrics.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf8")
    with (OUT / "queries.csv").open("w", newline="", encoding="utf-8-sig") as f:
        columns = [
            "task",
            "index",
            "qid",
            "mode",
            "cat",
            "gold",
            "shown",
            "total",
            "matched",
            "hit",
            "complete",
            "latest",
            "f1",
            "upstream",
            "refused",
            "correct",
            "tokens",
            "prompt",
            "output",
            "elapsed",
            "clipped",
            "extra",
            "pointers",
        ]
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for x in rows:
            data = {k: (" ".join(x[k]) if isinstance(x.get(k), list) else x.get(k)) for k in columns}
            if not x["gold"]:
                for label in ("matched", "hit", "complete"):
                    data[label] = None
            if x["cat"] != 6:
                data["latest"] = None
            w.writerow(data)


def main():
    p = argparse.ArgumentParser()
    for name in ("data", "lme", "judge", "tokenizer"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    rows = all_rows(args)
    summary = summarize(rows)
    publish(summary, rows)
    print("Verified", len(rows), "reader outputs and 510 LME grades.")


if __name__ == "__main__":
    main()
