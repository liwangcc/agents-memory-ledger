"""第三阶段：数据结构与训练偏差的统计（只做统计，不改判断）。输出 statistics.json。

词面重合只用于衡量“标签能否靠词面猜中”，不参与任何语义判断。
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import statistics as st
import sys
import unicodedata

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "scripts"))
from compare import pairs  # noqa: E402

KINDS = {"d": "直接问", "m": "一问两条", "i": "换说法问", "t": "任务", "s": "闲聊", "u": "库里没有答案"}
CJK = r"぀-ヿ一-鿿"


def tokens(text):
    """CJK 连续段的二字组 + 其他文字里长度不少于四的词（粗略去掉虚词）。"""
    text = unicodedata.normalize("NFKC", text).casefold()
    out = set(re.findall(r"[a-zß-ÿЀ-ӿ0-9][a-zß-ÿЀ-ӿ0-9_\-]{3,}", text))
    for run in re.findall(f"[{CJK}]+", text):
        out.update(run[i:i + 2] for i in range(len(run) - 1))
    return out


def containment(q, d):
    return len(q & d) / len(q) if q else 0.0


def auc(pos, neg):
    """正例分数高于负例的概率（并列算一半）。"""
    if not pos or not neg:
        return None
    ranked = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    total, i, n = 0.0, 0, len(ranked)
    while i < n:
        j = i
        while j < n and ranked[j][0] == ranked[i][0]:
            j += 1
        total += sum(label for _, label in ranked[i:j]) * ((i + j - 1) / 2 + 1)
        i = j
    return round((total - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)), 4)


def script_of(text):
    counts = Counter()
    for ch in text:
        if "぀" <= ch <= "ヿ":
            counts["kana"] += 1
        elif "一" <= ch <= "鿿":
            counts["han"] += 1
        elif "Ѐ" <= ch <= "ӿ":
            counts["cyrillic"] += 1
        elif ch.isascii() and ch.isalpha() or "À" <= ch <= "ÿ":
            counts["latin"] += 1
    if counts["kana"]:
        return "ja"
    return max(counts, key=counts.get) if counts else "none"


def summary(values):
    values = sorted(values)
    return dict(n=len(values), mean=round(st.mean(values), 2), median=st.median(values), min=values[0], max=values[-1])


def main():
    rows = list(pairs())
    messages = defaultdict(list)
    for r in rows:
        messages[(r["library"], r["message_index"])].append(r)
    out = {}

    # 1 规模与正负比例
    pos = sum(r["original"] == "YES" for r in rows)
    out["size"] = dict(libraries=len({r["library"] for r in rows}), messages=len(messages), pairs=len(rows),
                       positives=pos, negatives=len(rows) - pos, positive_rate=round(pos / len(rows), 4),
                       negatives_per_positive=round((len(rows) - pos) / pos, 1))

    # 2 类别
    kind_msgs = Counter(v[0]["kind"] for v in messages.values())
    kind_pos = Counter(r["kind"] for r in rows if r["original"] == "YES")
    targets = defaultdict(Counter)
    for v in messages.values():
        targets[v[0]["kind"]][len(v[0]["wanted"])] += 1
    out["kinds"] = {k: dict(meaning=KINDS[k], messages=kind_msgs[k], pairs=kind_msgs[k] * 24, positives=kind_pos[k],
                            positive_rate=round(kind_pos[k] / (kind_msgs[k] * 24), 4),
                            targets_per_message=dict(sorted(targets[k].items()))) for k in KINDS}
    out["targets_per_message_all"] = dict(sorted(Counter(len(v[0]["wanted"]) for v in messages.values()).items()))
    per_lib = defaultdict(Counter)
    index_ranges = defaultdict(set)
    for (lib, idx), v in messages.items():
        per_lib[lib][v[0]["kind"]] += 1
        index_ranges[v[0]["kind"]].add(idx)
    out["per_library_kind_counts"] = {lib: dict(sorted(c.items())) for lib, c in sorted(per_lib.items())}
    out["kind_index_ranges"] = {k: [min(v), max(v)] for k, v in sorted(index_ranges.items())}
    out["distinct_kind_layouts"] = len({tuple(sorted(c.items())) for lib, c in per_lib.items() if lib != "lib_05"})

    # 3 语言
    lang = {r["library"]: (r["lang"], r["theme"]) for r in rows}
    out["languages"] = dict(libraries=dict(sorted(Counter(l for l, _ in lang.values()).items())),
                            messages=dict(sorted(Counter(v[0]["lang"] for v in messages.values()).items())),
                            positives=dict(sorted(Counter(r["lang"] for r in rows if r["original"] == "YES").items())),
                            themes={lib: dict(lang=l, theme=t) for lib, (l, t) in sorted(lang.items())})
    expected = {"zh": "han", "en": "latin", "de": "latin", "ru": "cyrillic", "ja": "ja"}
    out["languages"]["cross_language_pairs"] = sum(
        script_of(r["query"]) != script_of(r["fact"]) for r in rows)
    out["languages"]["queries_not_in_library_language"] = sum(
        script_of(v[0]["query"]) != expected[v[0]["lang"]] for v in messages.values())
    facts = {(r["library"], r["fact_id"]): r for r in rows}
    kw_mix = defaultdict(Counter)
    for (lib, _), r in facts.items():
        for kw in r["keywords"]:
            kw_mix[lang[lib][0]][script_of(kw)] += 1
    out["languages"]["keyword_scripts_by_library_language"] = {k: dict(v) for k, v in sorted(kw_mix.items())}

    # 4 词面泄漏
    qtok = {key: tokens(v[0]["query"]) for key, v in messages.items()}
    body = {key: tokens(r["fact"]) for key, r in facts.items()}
    full = {key: body[key] | tokens(" ".join(r["keywords"])) for key, r in facts.items()}
    leak = {}
    for name, docs in (("content_only", body), ("content_plus_keywords", full)):
        scores = {(r["library"], r["message_index"], r["fact_id"]):
                  containment(qtok[(r["library"], r["message_index"])], docs[(r["library"], r["fact_id"])]) for r in rows}
        section = dict(pair_auc_all=auc([scores[(r["library"], r["message_index"], r["fact_id"])] for r in rows if r["original"] == "YES"],
                                        [scores[(r["library"], r["message_index"], r["fact_id"])] for r in rows if r["original"] == "NO"]))
        by_kind = {}
        for kind in "dmit":
            hit1 = allk = top5 = n = 0
            for (lib, idx), v in messages.items():
                if v[0]["kind"] != kind:
                    continue
                ranked = sorted(v, key=lambda r: -scores[(lib, idx, r["fact_id"])])
                wanted = set(v[0]["wanted"])
                n += 1
                hit1 += ranked[0]["fact_id"] in wanted
                allk += {r["fact_id"] for r in ranked[:len(wanted)]} == wanted
                top5 += wanted <= {r["fact_id"] for r in ranked[:5]}
            by_kind[kind] = dict(messages=n, top1_is_target=round(hit1 / n, 4), top_n_equals_targets=round(allk / n, 4),
                                 targets_within_top5=round(top5 / n, 4))
        section["rank_by_overlap"] = by_kind
        best = {key: max(scores[(key[0], key[1], r["fact_id"])] for r in v) for key, v in messages.items()}
        has = [best[k] for k, v in messages.items() if v[0]["wanted"]]
        section["max_overlap_auc_has_target_vs_u"] = auc(has, [best[k] for k, v in messages.items() if v[0]["kind"] == "u"])
        section["max_overlap_auc_has_target_vs_s"] = auc(has, [best[k] for k, v in messages.items() if v[0]["kind"] == "s"])
        section["mean_max_overlap_by_kind"] = {
            kind: round(st.mean(best[k] for k, v in messages.items() if v[0]["kind"] == kind), 3) for kind in KINDS}
        top5_pos = top5_n = 0
        for (lib, idx), v in messages.items():
            ranked = sorted(v, key=lambda r: -scores[(lib, idx, r["fact_id"])])[:5]
            top5_n += 5
            top5_pos += sum(r["original"] == "YES" for r in ranked)
        section["positive_rate_among_top5_by_overlap"] = round(top5_pos / top5_n, 4)
        leak[name] = section

    def kw_hit(r):
        q = unicodedata.normalize("NFKC", r["query"]).casefold()
        return any(len(k) >= 2 and unicodedata.normalize("NFKC", k).casefold() in q for k in r["keywords"])
    leak["keyword_verbatim_in_query"] = {
        label: round(st.mean(kw_hit(r) for r in rows if r["original"] == label), 4) for label in ("YES", "NO")}
    leak["keyword_verbatim_in_query_positive_by_kind"] = {
        kind: round(st.mean(kw_hit(r) for r in rows if r["original"] == "YES" and r["kind"] == kind), 4) for kind in "dmit"}
    out["lexical_leakage"] = leak

    # 5 长度
    out["query_length_chars_by_kind"] = {k: summary([len(v[0]["query"]) for v in messages.values() if v[0]["kind"] == k]) for k in KINDS}
    qlen = {k: len(v[0]["query"]) for k, v in messages.items()}
    out["query_length_auc_has_target_vs_s"] = auc([qlen[k] for k, v in messages.items() if v[0]["wanted"]],
                                                    [qlen[k] for k, v in messages.items() if v[0]["kind"] == "s"])

    def sentences(text):
        return len(re.findall(r"[。.!?！？](?:\s|$)|[。！？]", text))
    long_fact = {key: sentences(r["fact"]) >= 3 for key, r in facts.items()}
    out["fact_length"] = dict(
        long_facts=sum(long_fact.values()), short_facts=len(long_fact) - sum(long_fact.values()),
        long_per_library=dict(sorted(Counter(lib for (lib, _), v in long_fact.items() if v).items())),
        chars=dict(long=summary([len(facts[k]["fact"]) for k, v in long_fact.items() if v]),
                   short=summary([len(facts[k]["fact"]) for k, v in long_fact.items() if not v])))
    rate = {}
    for kind in "dmit":
        for flag in (True, False):
            sel = [r for r in rows if r["kind"] == kind and long_fact[(r["library"], r["fact_id"])] == flag]
            rate[f"{kind}_{'long' if flag else 'short'}"] = dict(
                pairs=len(sel), positives=sum(r["original"] == "YES" for r in sel),
                positive_rate=round(st.mean(r["original"] == "YES" for r in sel), 4))
    out["fact_length"]["positive_rate_by_kind_and_fact_length"] = rate

    # 6 事实覆盖
    times = Counter((r["library"], r["fact_id"]) for r in rows if r["original"] == "YES")
    dist = Counter(times.get(key, 0) for key in facts)
    out["fact_coverage"] = dict(facts=len(facts), times_as_target=dict(sorted(dist.items())),
                                never_target=dist[0],
                                never_target_long=sum(1 for k in facts if not times.get(k) and long_fact[k]),
                                never_target_short=sum(1 for k in facts if not times.get(k) and not long_fact[k]))
    by_kind_fact = defaultdict(set)
    for r in rows:
        if r["original"] == "YES":
            by_kind_fact[r["kind"]].add((r["library"], r["fact_id"]))
    out["fact_coverage"]["distinct_target_facts_by_kind"] = {k: len(v) for k, v in sorted(by_kind_fact.items())}
    out["fact_coverage"]["target_facts_only_seen_in_d"] = len(by_kind_fact["d"] - by_kind_fact["m"] - by_kind_fact["i"] - by_kind_fact["t"])

    # 7 重复
    def norm(text):
        return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())
    exact = Counter(v[0]["query"].strip() for v in messages.values())
    loose = defaultdict(list)
    for key, v in messages.items():
        loose[norm(v[0]["query"])].append((key, v[0]["kind"]))
    dup_groups = {q: m for q, m in loose.items() if len(m) > 1}
    out["duplicates"] = dict(
        exact_duplicate_queries=sum(c - 1 for c in exact.values() if c > 1),
        normalized_duplicate_groups=len(dup_groups),
        normalized_duplicate_messages=sum(len(m) for m in dup_groups.values()),
        by_kind=dict(Counter(k for m in dup_groups.values() for _, k in m)),
        examples=[dict(text=messages[m[0][0]][0]["query"], count=len(m), kinds=sorted({k for _, k in m}))
                  for q, m in sorted(dup_groups.items(), key=lambda kv: -len(kv[1]))[:12]],
        duplicate_fact_texts=sum(c - 1 for c in Counter(norm(r["fact"]) for r in facts.values()).values() if c > 1))
    layout = {lib: [tuple(messages[(lib, i)][0]["wanted"]) if (lib, i) in messages else None for i in range(36)]
              for lib in per_lib}
    parallel = []
    libs = sorted(layout)
    for a in range(len(libs)):
        for b in range(a + 1, len(libs)):
            same = sum(x == y for x, y in zip(layout[libs[a]], layout[libs[b]]) if x and y)
            total = sum(1 for x, y in zip(layout[libs[a]], layout[libs[b]]) if x and y)
            if total and same / total >= 0.6:
                parallel.append(dict(a=libs[a], b=libs[b], identical_target_sets=same, messages_with_targets=total))
    out["duplicates"]["libraries_with_parallel_label_layout"] = parallel

    # 8 审计结果
    table = Counter((r["original"], r["review"]) for r in rows)
    out["review"] = dict(
        confusion={f"original_{o}_review_{v}": table[(o, v)] for o in ("YES", "NO") for v in ("YES", "NO", "UNCERTAIN")},
        by_kind={k: {f"original_{o}_review_{v}": c for (o, v), c in sorted(
            Counter((r["original"], r["review"]) for r in rows if r["kind"] == k).items())} for k in KINDS},
        by_language={lg: {f"original_{o}_review_{v}": c for (o, v), c in sorted(
            Counter((r["original"], r["review"]) for r in rows if r["lang"] == lg).items())}
            for lg in sorted({r["lang"] for r in rows})},
        review_yes_total=sum(r["review"] == "YES" for r in rows),
        review_uncertain_total=sum(r["review"] == "UNCERTAIN" for r in rows))
    msg = Counter()
    for v in messages.values():
        orig = set(v[0]["wanted"])
        yes = {r["fact_id"] for r in v if r["review"] == "YES"}
        unc = {r["fact_id"] for r in v if r["review"] == "UNCERTAIN"}
        if yes == orig and not unc:
            msg["identical"] += 1
        elif yes - orig or (orig - yes - unc):
            msg["direct_conflict"] += 1
        else:
            msg["only_uncertain_differs"] += 1
        msg[f"review_yes_count_{min(len(yes), 4)}"] += 1
    out["review"]["messages"] = dict(sorted(msg.items()))
    out["review"]["messages_with_direct_conflict_by_kind"] = dict(Counter(
        v[0]["kind"] for v in messages.values()
        if ({r["fact_id"] for r in v if r["review"] == "YES"} - set(v[0]["wanted"]))
        or (set(v[0]["wanted"]) - {r["fact_id"] for r in v if r["review"] != "NO"})))
    tags = {}
    for tag in ("[隐含]", "[冲突]", "[关键词]"):
        sel = [r for r in rows if tag in r["note"]]
        tags[tag] = dict(pairs=len(sel), **{f"original_{o}_review_{v}": c for (o, v), c in sorted(
            Counter((r["original"], r["review"]) for r in sel).items())},
            by_kind=dict(Counter(r["kind"] for r in sel)))
    out["review"]["note_tags"] = tags
    t_msgs = [v for v in messages.values() if v[0]["kind"] == "t"]
    out["review"]["task_messages"] = dict(
        total=len(t_msgs),
        original_single_target=sum(len(v[0]["wanted"]) == 1 for v in t_msgs),
        review_adds_yes=sum(bool({r["fact_id"] for r in v if r["review"] == "YES"} - set(v[0]["wanted"])) for v in t_msgs),
        review_adds_yes_or_uncertain=sum(bool({r["fact_id"] for r in v if r["review"] != "NO"} - set(v[0]["wanted"])) for v in t_msgs))

    (HERE / "statistics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for key in ("size", "kinds", "targets_per_message_all", "kind_index_ranges", "distinct_kind_layouts", "lexical_leakage",
                "query_length_chars_by_kind", "query_length_auc_has_target_vs_s", "fact_length", "fact_coverage", "duplicates"):
        print(key, json.dumps(out[key], ensure_ascii=False))
    print("languages", json.dumps({k: v for k, v in out["languages"].items() if k != "themes"}, ensure_ascii=False))
    print("review", json.dumps(out["review"], ensure_ascii=False))


if __name__ == "__main__":
    main()
