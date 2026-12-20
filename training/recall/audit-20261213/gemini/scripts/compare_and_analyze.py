"""Unblinded comparison of frozen independent.jsonl against original labels + structural/bias audit."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

RAW_DIR = Path("C:/aiprojects/hermes-optimization/memory/recall-race/finetune/data")
AUDIT_DIR = Path("C:/aiprojects/agents-memory-ledger/training/recall/audit-20261213/gemini")
INDEPENDENT_PATH = AUDIT_DIR / "independent.jsonl"
INDEPENDENT_SHA_PATH = AUDIT_DIR / "independent.sha256"
DISAGREEMENTS_RAW_PATH = AUDIT_DIR / "disagreements_raw.json"
STATS_PATH = AUDIT_DIR / "statistics.json"

EXCLUDED_LIBS = {"lib_10", "lib_20", "lib_30"}
EXCLUDED_MSGS = {("lib_05", 18)}
TRAIN_LIBS = [f"lib_{n:02d}" for n in range(1, 31) if f"lib_{n:02d}" not in EXCLUDED_LIBS]


def detect_lang(lib_id: str) -> str:
    n = int(lib_id.split("_")[1])
    if 1 <= n <= 19:
        return "zh"
    if 21 <= n <= 26:
        return "en"
    if n == 27:
        return "ru"
    if n == 28:
        return "de"
    if n == 29:
        return "ja"
    return "unknown"


def char_ngrams(text: str, n: int = 2) -> set[str]:
    clean = re.sub(r"\s+", " ", text.lower().strip())
    if len(clean) < n:
        return {clean} if clean else set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def token_set(text: str) -> set[str]:
    # Word tokens for Latin/Cyrillic + 2-char shingles for CJK
    latin = set(re.findall(r"[a-zA-Z0-9\u0400-\u04ff\u00c0-\u024f]{2,}", text.lower()))
    cjk_runs = re.findall(r"[\u4e00-\u9fff\u3040-\u30ff]+", text)
    cjk = set()
    for run in cjk_runs:
        if len(run) == 1:
            cjk.add(run)
        else:
            for i in range(len(run) - 1):
                cjk.add(run[i : i + 2])
    return latin | cjk


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def kw_hit(query: str, keywords: list[str]) -> int:
    ql = query.lower()
    hits = 0
    for kw in keywords:
        k = kw.strip().lower()
        if len(k) >= 2 and k in ql:
            hits += 1
    return hits


def main() -> None:
    # Verify frozen hash hasn't been touched
    expected_sha = INDEPENDENT_SHA_PATH.read_text(encoding="utf-8").strip().split()[0]
    actual_sha = hashlib.sha256(INDEPENDENT_PATH.read_bytes()).hexdigest()
    assert actual_sha == expected_sha, "independent.jsonl SHA256 mismatch!"

    ind_rows = {}
    for line in INDEPENDENT_PATH.read_text(encoding="utf-8").splitlines():
        obj = json.loads(line)
        ind_rows[(obj["library"], obj["message_index"])] = obj
    assert len(ind_rows) == 971

    confusion = Counter()
    by_kind_confusion = defaultdict(Counter)
    by_lang_confusion = defaultdict(Counter)
    by_lib_confusion = defaultdict(Counter)
    by_msg_index_kind = defaultdict(Counter)
    by_msg_index_orig_pos = defaultdict(list)
    by_msg_index_rev_pos = defaultdict(list)

    orig_msg_target_dist = Counter()
    rev_msg_target_dist = Counter()
    orig_kind_counts = Counter()
    orig_kind_pos_pairs = Counter()
    orig_kind_total_pairs = Counter()
    orig_kind_target_dist = defaultdict(Counter)
    rev_kind_target_dist = defaultdict(Counter)

    lang_lib_counts = Counter()
    lang_msg_counts = Counter()
    lang_orig_pos = Counter()
    lang_rev_pos = Counter()

    # Leakage & surface feature accumulators
    query_len_by_has_pos = defaultdict(list)
    fact_len_by_orig_label = defaultdict(list)
    kw_count_by_orig_label = defaultdict(list)
    tok_overlap_by_orig_label = defaultdict(list)
    tok_overlap_by_kind_and_label = defaultdict(list)
    kw_hit_by_orig_label = defaultdict(list)
    kw_hit_by_kind_and_label = defaultdict(list)
    fact_pos_freq = Counter()  # how many times each a1..a24 is positive
    fact_pos_freq_by_slot = Counter()

    # Pattern checks on queries
    query_patterns = defaultdict(lambda: {"total": 0, "orig_pos_msgs": 0, "rev_pos_msgs": 0})
    all_queries = []
    all_facts = []

    # Keyword anomalies (automated checks)
    kw_stats = {
        "total_facts": 0,
        "facts_with_keywords": 0,
        "total_keywords": 0,
        "zh_facts_with_ascii_kw": 0,
        "non_en_facts_with_ascii_kw": 0,
        "kw_not_in_fact_content_ratio_mean": 0.0,
        "relation_in_kw_not_in_content": [],
    }
    kw_novel_ratios = []
    RELATION_WORDS = [
        "爸爸", "父亲", "妈妈", "母亲", "女儿", "大女儿", "儿子", "小儿子", "弟弟", "姐姐",
        "丈夫", "妻子", "公公", "外婆", "姥姥", "表哥", "室友", "大室友", "女室友",
        "我的生日", "我自己", "mom", "mother", "dad", "father", "little brother",
        "мамин", "маме", "папин", "папе", "сына", "息子", "妻",
    ]

    disagreements = []
    multi_target_omissions = []  # msgs where orig had >=1 YES and missed >=1 review YES
    zero_to_pos_msgs = []        # msgs where orig had 0 YES and review had >=1 YES (or UNCERTAIN)
    pos_to_zero_msgs = []        # msgs where orig had >=1 YES and review had 0 YES

    for lib_id in TRAIN_LIBS:
        lang = detect_lang(lib_id)
        lang_lib_counts[lang] += 1
        raw = json.loads((RAW_DIR / f"{lib_id}.json").read_text(encoding="utf-8"))
        facts = raw["facts"]  # [fid, content, kw]
        fact_map = {fid: (content, kw or []) for fid, content, kw in facts}

        for fid, content, kw in facts:
            kw_list = kw or []
            all_facts.append((lib_id, lang, fid, content, kw_list))
            kw_stats["total_facts"] += 1
            if kw_list:
                kw_stats["facts_with_keywords"] += 1
            kw_stats["total_keywords"] += len(kw_list)
            has_ascii = any(re.search(r"[A-Za-z]{3,}", k) and not re.search(r"[\u4e00-\u9fff\u0400-\u04ff\u3040-\u30ff]", k) for k in kw_list)
            if lang == "zh" and has_ascii:
                kw_stats["zh_facts_with_ascii_kw"] += 1
            if lang != "en" and has_ascii:
                kw_stats["non_en_facts_with_ascii_kw"] += 1
            if kw_list:
                novel = sum(1 for k in kw_list if k.lower() not in content.lower())
                kw_novel_ratios.append(novel / len(kw_list))
            cl = content.lower()
            injected = [
                w for w in RELATION_WORDS
                if any(w in k.lower() for k in kw_list) and w not in cl
            ]
            if injected:
                kw_stats["relation_in_kw_not_in_content"].append(
                    {"library": lib_id, "fact_id": fid, "content": content, "keywords": kw_list, "injected_terms": injected}
                )

        for idx, (kind, query, wanted) in enumerate(raw["msgs"]):
            if (lib_id, idx) in EXCLUDED_MSGS:
                continue
            ind = ind_rows[(lib_id, idx)]
            orig_yes = set(wanted)
            rev_yes = set(ind["yes"])
            rev_unc = set(ind["uncertain"])
            notes = ind.get("notes", {})

            all_queries.append((lib_id, lang, idx, kind, query, sorted(orig_yes), sorted(rev_yes), sorted(rev_unc)))
            lang_msg_counts[lang] += 1
            lang_orig_pos[lang] += len(orig_yes)
            lang_rev_pos[lang] += len(rev_yes)

            by_msg_index_kind[idx][kind] += 1
            by_msg_index_orig_pos[idx].append(len(orig_yes))
            by_msg_index_rev_pos[idx].append(len(rev_yes))

            orig_kind_counts[kind] += 1
            orig_kind_pos_pairs[kind] += len(orig_yes)
            orig_kind_total_pairs[kind] += 24
            orig_msg_target_dist[len(orig_yes)] += 1
            rev_msg_target_dist[len(rev_yes)] += 1
            orig_kind_target_dist[kind][len(orig_yes)] += 1
            rev_kind_target_dist[kind][len(rev_yes)] += 1

            query_len_by_has_pos["orig_pos" if orig_yes else "orig_zero"].append(len(query))
            query_len_by_has_pos["rev_pos" if rev_yes else "rev_zero"].append(len(query))

            # Surface query pattern tests
            pats = []
            if query.endswith("？") or query.endswith("?"):
                pats.append("ends_with_question_mark")
            else:
                pats.append("no_question_mark")
            if "分别" in query:
                pats.append("contains_分别")
            if query.startswith("帮我") or query.startswith("给我") or query.startswith("给"):
                pats.append("zh_starts_帮我_给")
            if query.startswith("嘿") or query.startswith("Hey") or query.startswith("Привет") or query.startswith("こんにちは"):
                pats.append("greeting_hey")
            if any(w in query for w in ("谢谢", "好的", "收到", "辛苦", "Thanks", "Sounds good", "Got it", "Danke", "Хорошо", "ありがとう", "了解")):
                pats.append("ack_or_thanks")
            if len(query) <= 12:
                pats.append("very_short_le_12_chars")
            for p in pats:
                query_patterns[p]["total"] += 1
                if orig_yes:
                    query_patterns[p]["orig_pos_msgs"] += 1
                if rev_yes:
                    query_patterns[p]["rev_pos_msgs"] += 1

            # Multi-target omission tracking
            missed_yes = sorted(rev_yes - orig_yes, key=lambda x: int(x[1:]))
            extra_orig = sorted(orig_yes - rev_yes - rev_unc, key=lambda x: int(x[1:]))
            if orig_yes and missed_yes:
                multi_target_omissions.append({
                    "library": lib_id,
                    "message_index": idx,
                    "kind": kind,
                    "query": query,
                    "original_yes": sorted(orig_yes, key=lambda x: int(x[1:])),
                    "review_yes": sorted(rev_yes, key=lambda x: int(x[1:])),
                    "missed_in_original": missed_yes,
                })
            if not orig_yes and (rev_yes or rev_unc):
                zero_to_pos_msgs.append({
                    "library": lib_id, "message_index": idx, "kind": kind, "query": query,
                    "review_yes": sorted(rev_yes), "review_uncertain": sorted(rev_unc),
                })
            if orig_yes and not rev_yes:
                pos_to_zero_msgs.append({
                    "library": lib_id, "message_index": idx, "kind": kind, "query": query,
                    "original_yes": sorted(orig_yes), "review_uncertain": sorted(rev_unc),
                })

            q_toks = token_set(query)
            for fid, content, kw in facts:
                kw_list = kw or []
                orig_lbl = "YES" if fid in orig_yes else "NO"
                rev_lbl = "YES" if fid in rev_yes else ("UNCERTAIN" if fid in rev_unc else "NO")
                key = f"orig_{orig_lbl}__rev_{rev_lbl}"
                confusion[key] += 1
                by_kind_confusion[kind][key] += 1
                by_lang_confusion[lang][key] += 1
                by_lib_confusion[lib_id][key] += 1

                if orig_lbl == "YES":
                    fact_pos_freq[(lib_id, fid)] += 1
                    fact_pos_freq_by_slot[fid] += 1

                # Lexical & length features
                fact_len_by_orig_label[orig_lbl].append(len(content))
                kw_count_by_orig_label[orig_lbl].append(len(kw_list))
                f_toks = token_set(content + " " + " ".join(kw_list))
                ov = jaccard(q_toks, f_toks)
                tok_overlap_by_orig_label[orig_lbl].append(ov)
                tok_overlap_by_kind_and_label[f"{kind}__{orig_lbl}"].append(ov)
                kh = kw_hit(query, kw_list)
                kw_hit_by_orig_label[orig_lbl].append(kh)
                kw_hit_by_kind_and_label[f"{kind}__{orig_lbl}"].append(kh)

                if orig_lbl != rev_lbl:
                    disagreements.append({
                        "library": lib_id,
                        "lang": lang,
                        "kind": kind,
                        "message_index": idx,
                        "fact_id": fid,
                        "query": query,
                        "fact": content,
                        "keywords": kw_list,
                        "original": orig_lbl,
                        "review": rev_lbl,
                        "original_wanted_all": sorted(orig_yes, key=lambda x: int(x[1:])),
                        "review_yes_all": sorted(rev_yes, key=lambda x: int(x[1:])),
                        "blind_note": notes.get(fid, ""),
                    })

    kw_stats["kw_not_in_fact_content_ratio_mean"] = round(statistics.mean(kw_novel_ratios), 4)

    # Check exact duplicate queries & near-duplicate queries across libraries
    query_text_map = defaultdict(list)
    for lib_id, lang, idx, kind, q, oy, ry, ru in all_queries:
        norm = re.sub(r"\s+", " ", q.strip().lower())
        query_text_map[norm].append(f"{lib_id}/{idx}")
    exact_dup_queries = {q: locs for q, locs in query_text_map.items() if len(locs) > 1}

    # Facts never positive in original data
    never_pos_facts = []
    for lib_id, lang, fid, content, kw_list in all_facts:
        if fact_pos_freq[(lib_id, fid)] == 0:
            never_pos_facts.append({"library": lib_id, "fact_id": fid, "content": content})

    # Compute summary stats helper
    def summarize_nums(vals: list[float]) -> dict:
        if not vals:
            return {"n": 0}
        return {
            "n": len(vals),
            "mean": round(statistics.mean(vals), 4),
            "median": round(statistics.median(vals), 4),
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
        }

    # Check token-overlap AUC / simple threshold accuracy (shortcut diagnostic!)
    pos_ovs = tok_overlap_by_orig_label["YES"]
    neg_ovs = tok_overlap_by_orig_label["NO"]
    pos_kh = kw_hit_by_orig_label["YES"]
    neg_kh = kw_hit_by_orig_label["NO"]

    # Entity-overlap check for negatives: how many negative pairs share zero tokens with query?
    neg_zero_overlap = sum(1 for x in neg_ovs if x == 0.0)
    pos_zero_overlap = sum(1 for x in pos_ovs if x == 0.0)
    neg_zero_kwhit = sum(1 for x in neg_kh if x == 0)
    pos_zero_kwhit = sum(1 for x in pos_kh if x == 0)

    # Check per-index rigidity
    index_rigidity = {}
    for idx in range(36):
        index_rigidity[str(idx)] = {
            "kinds": dict(by_msg_index_kind[idx]),
            "orig_pos_mean": round(statistics.mean(by_msg_index_orig_pos[idx]), 3),
            "rev_pos_mean": round(statistics.mean(by_msg_index_rev_pos[idx]), 3),
        }

    # Compute simple rule baseline accuracy on original labels to quantify shortcut risk
    stats_out = {
        "independent_sha256": actual_sha,
        "scope": {"libraries": 27, "messages": 971, "pairs": 23304},
        "overall_confusion": dict(confusion),
        "totals": {
            "orig_yes": confusion["orig_YES__rev_YES"] + confusion["orig_YES__rev_NO"] + confusion["orig_YES__rev_UNCERTAIN"],
            "orig_no": confusion["orig_NO__rev_YES"] + confusion["orig_NO__rev_NO"] + confusion["orig_NO__rev_UNCERTAIN"],
            "rev_yes": confusion["orig_YES__rev_YES"] + confusion["orig_NO__rev_YES"],
            "rev_no": confusion["orig_YES__rev_NO"] + confusion["orig_NO__rev_NO"],
            "rev_uncertain": confusion["orig_YES__rev_UNCERTAIN"] + confusion["orig_NO__rev_UNCERTAIN"],
            "orig_pos_ratio": round(
                (confusion["orig_YES__rev_YES"] + confusion["orig_YES__rev_NO"] + confusion["orig_YES__rev_UNCERTAIN"]) / 23304, 5
            ),
            "rev_pos_ratio": round((confusion["orig_YES__rev_YES"] + confusion["orig_NO__rev_YES"]) / 23304, 5),
            "total_disagreements_including_uncertain": len(disagreements),
            "strict_disagreements_yes_no_only": confusion["orig_NO__rev_YES"] + confusion["orig_YES__rev_NO"],
            "orig_no_rev_yes": confusion["orig_NO__rev_YES"],
            "orig_yes_rev_no": confusion["orig_YES__rev_NO"],
            "orig_no_rev_uncertain": confusion["orig_NO__rev_UNCERTAIN"],
            "orig_yes_rev_uncertain": confusion["orig_YES__rev_UNCERTAIN"],
        },
        "by_original_kind": {
            k: {
                "messages": orig_kind_counts[k],
                "total_pairs": orig_kind_total_pairs[k],
                "orig_yes_pairs": orig_kind_pos_pairs[k],
                "confusion": dict(by_kind_confusion[k]),
                "orig_target_count_dist": dict(sorted(orig_kind_target_dist[k].items())),
                "rev_target_count_dist": dict(sorted(rev_kind_target_dist[k].items())),
            }
            for k in sorted(orig_kind_counts)
        },
        "by_language": {
            lang: {
                "libraries": lang_lib_counts[lang],
                "messages": lang_msg_counts[lang],
                "orig_yes_pairs": lang_orig_pos[lang],
                "rev_yes_pairs": lang_rev_pos[lang],
                "confusion": dict(by_lang_confusion[lang]),
            }
            for lang in sorted(lang_lib_counts)
        },
        "by_library": {lib_id: dict(by_lib_confusion[lib_id]) for lib_id in TRAIN_LIBS},
        "message_target_count_distribution": {
            "original": dict(sorted(orig_msg_target_dist.items())),
            "independent_review": dict(sorted(rev_msg_target_dist.items())),
        },
        "message_index_rigidity": index_rigidity,
        "multi_target_omissions_count": len(multi_target_omissions),
        "zero_to_pos_or_unc_msgs": zero_to_pos_msgs,
        "pos_to_zero_msgs": pos_to_zero_msgs,
        "surface_and_leakage_features": {
            "query_length": {k: summarize_nums(v) for k, v in query_len_by_has_pos.items()},
            "fact_length_by_orig_label": {k: summarize_nums(v) for k, v in fact_len_by_orig_label.items()},
            "kw_count_by_orig_label": {k: summarize_nums(v) for k, v in kw_count_by_orig_label.items()},
            "token_jaccard_by_orig_label": {k: summarize_nums(v) for k, v in tok_overlap_by_orig_label.items()},
            "token_jaccard_by_kind_and_label": {k: summarize_nums(v) for k, v in sorted(tok_overlap_by_kind_and_label.items())},
            "kw_hit_by_orig_label": {k: summarize_nums(v) for k, v in kw_hit_by_orig_label.items()},
            "kw_hit_by_kind_and_label": {k: summarize_nums(v) for k, v in sorted(kw_hit_by_kind_and_label.items())},
            "zero_token_overlap_rate": {
                "orig_NO": round(neg_zero_overlap / len(neg_ovs), 4),
                "orig_YES": round(pos_zero_overlap / len(pos_ovs), 4),
            },
            "zero_kw_hit_rate": {
                "orig_NO": round(neg_zero_kwhit / len(neg_kh), 4),
                "orig_YES": round(pos_zero_kwhit / len(pos_kh), 4),
            },
            "query_surface_patterns": dict(query_patterns),
            "fact_slot_positive_counts": {f"a{i}": fact_pos_freq_by_slot[f"a{i}"] for i in range(1, 25)},
            "never_positive_facts_count": len(never_pos_facts),
            "never_positive_facts_sample": never_pos_facts[:20],
        },
        "exact_duplicate_queries": exact_dup_queries,
        "keyword_analysis": {
            "total_facts": kw_stats["total_facts"],
            "facts_with_keywords": kw_stats["facts_with_keywords"],
            "total_keywords": kw_stats["total_keywords"],
            "zh_facts_with_ascii_kw": kw_stats["zh_facts_with_ascii_kw"],
            "non_en_facts_with_ascii_kw": kw_stats["non_en_facts_with_ascii_kw"],
            "kw_not_in_fact_content_ratio_mean": kw_stats["kw_not_in_fact_content_ratio_mean"],
            "relation_injected_in_kw_count": len(kw_stats["relation_in_kw_not_in_content"]),
            "relation_injected_in_kw": kw_stats["relation_in_kw_not_in_content"],
        },
    }

    STATS_PATH.write_text(json.dumps(stats_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    DISAGREEMENTS_RAW_PATH.write_text(
        json.dumps(disagreements, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("=== OVERALL CONFUSION ===")
    for k, v in sorted(confusion.items()):
        print(f"  {k}: {v}")
    print("\n=== BY ORIGINAL KIND ===")
    for k, info in stats_out["by_original_kind"].items():
        print(f"  {k}: msgs={info['messages']}, orig_yes={info['orig_yes_pairs']}, conf={info['confusion']}")
    print(f"\nMulti-target omissions (msgs where orig>=1 & missed rev YES): {len(multi_target_omissions)}")
    print(f"Zero->Pos/Unc msgs: {len(zero_to_pos_msgs)}")
    print(f"Pos->Zero msgs: {len(pos_to_zero_msgs)}")
    print(f"Exact duplicate queries: {len(exact_dup_queries)}")
    print(f"Never-positive facts (out of 648): {len(never_pos_facts)}")
    print(f"Relation injected in KW only: {len(kw_stats['relation_in_kw_not_in_content'])}")


if __name__ == "__main__":
    main()
