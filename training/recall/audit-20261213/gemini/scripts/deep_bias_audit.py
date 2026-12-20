"""Deep structural & bias diagnostics + readable dump of all disagreements."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import statistics

RAW_DIR = Path("C:/aiprojects/hermes-optimization/memory/recall-race/finetune/data")
AUDIT_DIR = Path("C:/aiprojects/agents-memory-ledger/training/recall/audit-20261213/gemini")
STATS_PATH = AUDIT_DIR / "statistics.json"
DISAGREEMENTS_RAW_PATH = AUDIT_DIR / "disagreements_raw.json"

EXCLUDED_LIBS = {"lib_10", "lib_20", "lib_30"}
EXCLUDED_MSGS = {("lib_05", 18)}
TRAIN_LIBS = [f"lib_{n:02d}" for n in range(1, 31) if f"lib_{n:02d}" not in EXCLUDED_LIBS]


def compute_roc_auc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Exact Mann-Whitney U ROC-AUC."""
    combined = [(s, 1) for s in pos_scores] + [(s, 0) for s in neg_scores]
    combined.sort(key=lambda x: x[0])
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    rank_sum = 0.0
    i = 0
    while i < len(combined):
        j = i
        while j < len(combined) and combined[j][0] == combined[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        pos_in_tie = sum(1 for k in range(i, j) if combined[k][1] == 1)
        rank_sum += pos_in_tie * avg_rank
        i = j
    u = rank_sum - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def token_set(text: str) -> set[str]:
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


def main() -> None:
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    disagreements = json.loads(DISAGREEMENTS_RAW_PATH.read_text(encoding="utf-8"))

    # 1. Compute shortcut AUCs:
    #    - Content-only lexical Jaccard
    #    - Keyword-only hit count
    #    - Content+KW lexical Jaccard
    #    - Query-has-question-mark + overlap
    pos_c, neg_c = [], []
    pos_ck, neg_ck = [], []
    pos_kh, neg_kh = [], []
    pos_ck_by_kind = defaultdict(list)
    neg_ck_by_kind = defaultdict(list)

    # Hard negative analysis: for each message with >=1 positive, how many negatives share >=1 token with query
    neg_overlap_buckets = Counter()
    msg_has_any_hard_neg_by_kind = defaultdict(Counter)

    # Check if message index -> kind is 100% deterministic
    idx_to_kinds = defaultdict(set)

    # Check cross-library identical structure / clone clusters
    lib_fact_numbers = {}
    for lib_id in TRAIN_LIBS:
        raw = json.loads((RAW_DIR / f"{lib_id}.json").read_text(encoding="utf-8"))
        facts = raw["facts"]
        lib_fact_numbers[lib_id] = [re.findall(r"\d+", c) for _, c, _ in facts]
        for idx, (kind, query, wanted) in enumerate(raw["msgs"]):
            if (lib_id, idx) in EXCLUDED_MSGS:
                continue
            idx_to_kinds[idx].add(kind)
            wanted_set = set(wanted)
            qt = token_set(query)
            ql = query.lower()
            hard_negs = 0
            for fid, content, kw in facts:
                kw_list = kw or []
                ct = token_set(content)
                kt = token_set(" ".join(kw_list))
                ckt = ct | kt
                ov_c = len(qt & ct) / len(qt | ct) if (qt and ct) else 0.0
                ov_ck = len(qt & ckt) / len(qt | ckt) if (qt and ckt) else 0.0
                kh = sum(1 for k in kw_list if len(k.strip()) >= 2 and k.strip().lower() in ql)
                if fid in wanted_set:
                    pos_c.append(ov_c)
                    pos_ck.append(ov_ck)
                    pos_kh.append(kh)
                    pos_ck_by_kind[kind].append(ov_ck)
                else:
                    neg_c.append(ov_c)
                    neg_ck.append(ov_ck)
                    neg_kh.append(kh)
                    neg_ck_by_kind[kind].append(ov_ck)
                    if ov_ck == 0.0:
                        neg_overlap_buckets["zero_overlap"] += 1
                    elif ov_ck < 0.05:
                        neg_overlap_buckets["very_low_lt_0.05"] += 1
                    elif ov_ck < 0.15:
                        neg_overlap_buckets["moderate_0.05_to_0.15"] += 1
                    else:
                        neg_overlap_buckets["high_ge_0.15"] += 1
                    if ov_ck >= 0.05:
                        hard_negs += 1
            msg_has_any_hard_neg_by_kind[kind]["has_hard_neg" if hard_negs > 0 else "no_hard_neg"] += 1

    # Check within-message ranking accuracy of simple lexical overlap on single-target messages!
    # Also check how many messages have the SAME target count by index
    auc_c = compute_roc_auc(pos_c, neg_c)
    auc_ck = compute_roc_auc(pos_ck, neg_ck)
    auc_kh = compute_roc_auc(pos_kh, neg_kh)
    auc_by_kind = {}
    for k in ("d", "i", "m", "t"):
        auc_by_kind[k] = round(compute_roc_auc(pos_ck_by_kind[k], neg_ck_by_kind[k]), 4)

    # Check query-only surface features separating answerable (d/i/m/t) vs zero-target (u/s)!
    # Check per-kind query patterns
    kind_qmark = defaultdict(Counter)
    kind_len = defaultdict(list)
    kind_starts = defaultdict(Counter)
    for lib_id in TRAIN_LIBS:
        raw = json.loads((RAW_DIR / f"{lib_id}.json").read_text(encoding="utf-8"))
        for idx, (kind, query, wanted) in enumerate(raw["msgs"]):
            if (lib_id, idx) in EXCLUDED_MSGS:
                continue
            has_q = query.endswith("?") or query.endswith("？")
            kind_qmark[kind]["qmark" if has_q else "no_qmark"] += 1
            kind_len[kind].append(len(query))
            first_tok = query[:2]
            kind_starts[kind][first_tok] += 1

    # Check small-talk entity mention rate (how many 's' messages mention an entity from the library!)
    s_mentions_entity = 0
    s_total = 0
    u_mentions_entity = 0
    u_total = 0
    for lib_id in TRAIN_LIBS:
        raw = json.loads((RAW_DIR / f"{lib_id}.json").read_text(encoding="utf-8"))
        # collect proper-like tokens from facts
        fact_tokens = set()
        for _, content, _ in raw["facts"]:
            fact_tokens |= token_set(content)
        for idx, (kind, query, wanted) in enumerate(raw["msgs"]):
            if (lib_id, idx) in EXCLUDED_MSGS:
                continue
            qt = token_set(query)
            shared = bool(qt & fact_tokens)
            if kind == "s":
                s_total += 1
                if shared:
                    s_mentions_entity += 1
            elif kind == "u":
                u_total += 1
                if shared:
                    u_mentions_entity += 1

    # Check token lengths of prompts to verify truncation & length differences
    # (Using simple char length as proxy + manifest says truncated=0)
    extra = {
        "index_to_kind_100pct_fixed": all(len(v) == 1 for v in idx_to_kinds.values()),
        "index_to_kind_map": {str(i): sorted(v)[0] for i, v in sorted(idx_to_kinds.items())},
        "lexical_shortcut_roc_auc": {
            "content_only_jaccard": round(auc_c, 4),
            "content_plus_kw_jaccard": round(auc_ck, 4),
            "exact_kw_substring_hits": round(auc_kh, 4),
            "within_kind_content_plus_kw_jaccard": auc_by_kind,
        },
        "negative_difficulty_buckets": dict(neg_overlap_buckets),
        "negative_zero_overlap_pct": round(neg_overlap_buckets["zero_overlap"] / len(neg_ck) * 100, 2),
        "kind_question_mark_dist": {k: dict(v) for k, v in sorted(kind_qmark.items())},
        "kind_query_char_len_mean": {k: round(statistics.mean(v), 2) for k, v in sorted(kind_len.items())},
        "kind_top_prefixes": {k: kind_starts[k].most_common(6) for k in sorted(kind_starts)},
        "small_talk_shares_fact_token_rate": round(s_mentions_entity / s_total, 4),
        "unanswerable_shares_fact_token_rate": round(u_mentions_entity / u_total, 4),
    }

    stats["deep_bias_diagnostics"] = extra
    STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=== DEEP BIAS DIAGNOSTICS ===")
    print(json.dumps(extra, ensure_ascii=False, indent=2))

    print("\n=== ALL 6 ORIG_YES DISAGREEMENTS ===")
    for x in disagreements:
        if x["original"] == "YES":
            print(f"{x['library']}/{x['message_index']} ({x['kind']}) {x['fact_id']} orig={x['original']} rev={x['review']}")
            print(f"  Q: {x['query']}")
            print(f"  F: {x['fact']}")
            print(f"  orig_all={x['original_wanted_all']} rev_all={x['review_yes_all']} note={x['blind_note']}")

    print("\n=== ALL 84 ORIG_NO -> REV_YES DISAGREEMENTS ===")
    no_yes = [x for x in disagreements if x["original"] == "NO" and x["review"] == "YES"]
    for i, x in enumerate(no_yes, 1):
        print(f"{i:2d}. {x['library']}/{x['message_index']} ({x['kind']}) {x['fact_id']} | orig={x['original_wanted_all']}")
        print(f"    Q: {x['query']}")
        print(f"    F: {x['fact']}")
        if x["blind_note"]:
            print(f"    note: {x['blind_note']}")


if __name__ == "__main__":
    main()
