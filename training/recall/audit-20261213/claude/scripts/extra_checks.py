"""补充统计：负例难度、难负例里的标签噪声、句式模板、跨语言。结果并入 statistics.json 的 extra 字段。"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "scripts"))
from compare import pairs  # noqa: E402
from dataset_stats import containment, tokens  # noqa: E402


def language(text):
    if re.search("[぀-ヿ]", text):
        return "ja"
    if re.search("[一-鿿]", text):
        return "zh"
    if re.search("[Ѐ-ӿ]", text):
        return "ru"
    return "latin"


PATTERNS = {
    "favorite": r"最喜欢|喜欢|favorite|favourite|lieb|любим|好き",
    "how_much_many": r"多少|几个|几栋|how much|how many|wie viele|сколько|いくら|どのくらい",
    "past_event": r"去年|上个月|上周|上次|昨天|以前|last (month|year|summer|night)|letzten|в этом году|今年の",
    "imperative_opener": r"^(帮我|给|请|把)|^(write|draft|set up|set|create|add|make|plan|put|update|send|order|prepare|find|fix|reply|rewrite|compare|tell)\b"
                         r"|^(schreib|trag|richte|lege|plane)|^(напиши|составь|запиши|поставь)|(ください|して|作って|伝えて)$",
    "two_part": r"分别|，.*(谁|什么|怎么|哪|多久|几)|, and |\band (who|what|how|when|where|do)\b|, und |\bи (во сколько|когда|где)|と、|それぞれ",
}


def main():
    rows = list(pairs())
    messages = defaultdict(list)
    for r in rows:
        messages[(r["library"], r["message_index"])].append(r)
    extra = {}

    extra["cross_language_pairs_strict"] = sum(language(r["query"]) != language(r["fact"]) for r in rows)
    extra["cross_language_positive_pairs"] = sum(
        language(r["query"]) != language(r["fact"]) for r in rows if r["original"] == "YES")

    score = {}
    for r in rows:
        doc = tokens(r["fact"]) | tokens(" ".join(r["keywords"]))
        score[(r["library"], r["message_index"], r["fact_id"])] = containment(tokens(r["query"]), doc)
    neg = [score[(r["library"], r["message_index"], r["fact_id"])] for r in rows if r["original"] == "NO"]
    extra["negatives_overlap"] = dict(
        zero=round(sum(v == 0 for v in neg) / len(neg), 4),
        below_0_1=round(sum(v < 0.1 for v in neg) / len(neg), 4),
        at_least_0_3=round(sum(v >= 0.3 for v in neg) / len(neg), 4))
    neg_task = [score[(r["library"], r["message_index"], r["fact_id"])] for r in rows
                if r["original"] == "NO" and r["kind"] in "dmit"]
    extra["negatives_overlap_in_messages_with_targets"] = dict(
        zero=round(sum(v == 0 for v in neg_task) / len(neg_task), 4), pairs=len(neg_task))

    # 每条消息词面最接近的五条事实里，原标与独立判断的构成（近似推理时判断器真正读到的候选）
    top5, rest = Counter(), Counter()
    for (lib, idx), v in messages.items():
        ranked = sorted(v, key=lambda r: -score[(lib, idx, r["fact_id"])])
        for i, r in enumerate(ranked):
            (top5 if i < 5 else rest)[(r["original"], r["review"])] += 1
    fmt = lambda c: {f"original_{o}_review_{v}": n for (o, v), n in sorted(c.items())}
    extra["top5_by_overlap"] = fmt(top5)
    extra["outside_top5"] = fmt(rest)
    hard_neg = sum(n for (o, _), n in top5.items() if o == "NO")
    extra["top5_negative_noise"] = dict(
        negatives=hard_neg, review_yes=top5[("NO", "YES")], review_uncertain=top5[("NO", "UNCERTAIN")],
        yes_rate=round(top5[("NO", "YES")] / hard_neg, 4),
        yes_or_uncertain_rate=round((top5[("NO", "YES")] + top5[("NO", "UNCERTAIN")]) / hard_neg, 4))
    easy_neg = sum(n for (o, _), n in rest.items() if o == "NO")
    extra["outside_top5_negative_noise"] = dict(
        negatives=easy_neg, review_yes=rest[("NO", "YES")], review_uncertain=rest[("NO", "UNCERTAIN")],
        yes_or_uncertain_rate=round((rest[("NO", "YES")] + rest[("NO", "UNCERTAIN")]) / easy_neg, 4))

    shares = {}
    for name, pattern in PATTERNS.items():
        rx = re.compile(pattern, re.I)
        by = defaultdict(list)
        for v in messages.values():
            by[v[0]["kind"]].append(bool(rx.search(v[0]["query"].strip())))
        shares[name] = {k: round(sum(x) / len(x), 3) for k, x in sorted(by.items())}
    extra["query_pattern_share_by_kind"] = shares

    best = {key: max(score[(key[0], key[1], r["fact_id"])] for r in v) for key, v in messages.items()}
    extra["small_talk_with_any_overlap"] = round(
        sum(best[k] > 0 for k, v in messages.items() if v[0]["kind"] == "s")
        / sum(v[0]["kind"] == "s" for v in messages.values()), 3)
    extra["unanswerable_with_overlap_at_least_0_3"] = round(
        sum(best[k] >= 0.3 for k, v in messages.items() if v[0]["kind"] == "u")
        / sum(v[0]["kind"] == "u" for v in messages.values()), 3)

    # 正例按词面重合分桶：重合为零的正例只能靠语义找到
    def bucket(v):
        return "0" if v == 0 else "0-0.1" if v < 0.1 else "0.1-0.3" if v < 0.3 else ">=0.3"
    pos_bucket = defaultdict(Counter)
    for r in rows:
        if r["original"] == "YES":
            pos_bucket[r["kind"]][bucket(score[(r["library"], r["message_index"], r["fact_id"])])] += 1
    extra["original_positives_by_overlap_bucket"] = {k: dict(v) for k, v in sorted(pos_bucket.items())}
    extra["original_positives_low_overlap_total"] = sum(v["0"] + v["0-0.1"] for v in pos_bucket.values())
    extra["original_negatives_high_overlap_total"] = sum(v >= 0.3 for v in neg)
    review_bucket = defaultdict(Counter)
    for r in rows:
        if r["review"] == "YES":
            review_bucket[bucket(score[(r["library"], r["message_index"], r["fact_id"])])][r["original"]] += 1
    extra["review_yes_by_overlap_bucket"] = {
        k: dict(v, original_yes_share=round(v["YES"] / (v["YES"] + v["NO"]), 3)) for k, v in sorted(review_bucket.items())}

    # 关键词：数量、只靠关键词才有的词面桥
    facts = {(r["library"], r["fact_id"]): r for r in rows}
    extra["keywords_per_fact"] = dict(sorted(Counter(len(r["keywords"]) for r in facts.values()).items()))

    def keyword_only_bridge(r):
        q, body = r["query"].casefold(), r["fact"].casefold()
        return any(len(k) >= 2 and k.casefold() in q and k.casefold() not in body for k in r["keywords"])
    extra["keyword_only_bridge"] = {
        label: round(sum(keyword_only_bridge(r) for r in rows if r["original"] == label)
                     / sum(r["original"] == label for r in rows), 4) for label in ("YES", "NO")}
    extra["keyword_only_bridge_positive_by_kind"] = {
        k: round(sum(keyword_only_bridge(r) for r in rows if r["original"] == "YES" and r["kind"] == k)
                 / sum(r["original"] == "YES" and r["kind"] == k for r in rows), 4) for k in "dmit"}
    union = re.compile("|".join(PATTERNS[k] for k in ("favorite", "how_much_many", "past_event")), re.I)
    by = defaultdict(list)
    for v in messages.values():
        by[v[0]["kind"]].append(bool(union.search(v[0]["query"])))
    extra["attribute_template_share_by_kind"] = {k: round(sum(x) / len(x), 3) for k, x in sorted(by.items())}
    extra["query_length_over_100_chars"] = sum(len(v[0]["query"]) > 100 for v in messages.values())
    extra["fact_length_max_chars"] = max(len(r["fact"]) for r in facts.values())

    path = HERE / "statistics.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["extra"] = extra
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(extra, ensure_ascii=False, indent=1))
    if "--tasks" in sys.argv:
        for (lib, idx), v in sorted(messages.items()):
            if v[0]["kind"] != "t":
                continue
            yes = [r["fact_id"] for r in v if r["review"] == "YES"]
            unc = [r["fact_id"] for r in v if r["review"] == "UNCERTAIN"]
            if set(yes) != set(v[0]["wanted"]) or unc:
                print(f"{lib}/{idx} wanted={v[0]['wanted']} yes={yes} unc={unc} | {v[0]['query'][:60]}")


if __name__ == "__main__":
    main()
