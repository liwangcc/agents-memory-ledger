"""Finalize disagreements.jsonl (189 lines, all with specific reasons) and enrich statistics.json."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import statistics

RAW_DIR = Path("C:/aiprojects/hermes-optimization/memory/recall-race/finetune/data")
AUDIT_DIR = Path("C:/aiprojects/agents-memory-ledger/training/recall/audit-20261213/gemini")
INDEPENDENT_PATH = AUDIT_DIR / "independent.jsonl"
INDEPENDENT_SHA_PATH = AUDIT_DIR / "independent.sha256"
DISAGREEMENTS_RAW_PATH = AUDIT_DIR / "disagreements_raw.json"
DISAGREEMENTS_OUT_PATH = AUDIT_DIR / "disagreements.jsonl"
STATS_PATH = AUDIT_DIR / "statistics.json"

MANUAL_REASONS = {
    ("lib_01", 19, "a6"): "列下月家庭大采购清单需包含程朗牛奶/鸡蛋白过敏的固定替代采购项（燕麦奶、仅用蛋黄）并避开奶制品",
    ("lib_02", 20, "a6"): "周末办聚会安排时间与接待访客需遵守公寓23点门禁刷卡及22点后访客不过夜须报备的规则",
    ("lib_02", 22, "a4"): "按实际天数结算段嘉搬走分摊必须知道段嘉住主卧且房租比他人多300元",
    ("lib_02", 22, "a10"): "按实际天数结算段嘉搬走分摊必须包含三人平摊的燃气费项目",
    ("lib_06", 10, "a19"): "问题明确问“宋雨和陈默分别管什么、什么时候能找”，a19直接给出陈默每天上午10点前不开会的联系时段",
    ("lib_09", 23, "a2"): "配置新终端字体和字号需知道终端为WezTerm且字体要求等宽字体",
    ("lib_11", 23, "a14"): "a14仅说明江薇和施航的需求评审由侯明主持，与起草发给江薇的需求说明内容无直接关系，疑为关键词误标",
    ("lib_17", 18, "a10"): "预约郭师傅上门清洗热水器可由a10确认郭师傅为小区维修师傅且擅长热水器维修",
    ("lib_19", 10, "a6"): "问题明确问“陆野能不能用我的游戏账号和电脑”，a6直接规定“游戏账号密码不能告诉别人，包括陆野”，原标注漏标",
    ("lib_19", 10, "a11"): "a11仅说陆野自己电脑配置弱只能开中等画质，完全不回答陆野能否使用“我”的游戏账号和电脑，属明确标错",
    ("lib_19", 20, "a19"): "写存档备份提醒除网盘自动备份(a4)外，还需遵循a19分游戏建文件夹、命名写日期进度、重要节点单独存的备份规范",
    ("lib_22", 20, "a6"): "规划新dashboard上线发布(rollout)必须遵守a6“部署在K8s且每次发布先走canary”的发布架构规则",
    ("lib_23", 12, "a7"): "a9已完整回答定金安排及源文件交付时机（尾款结清前不交源文件），a7仅列交付格式不回答“何时交付”，疑为凑双目标误标",
    ("lib_28", 20, "a6"): "规划新Dashboard上线发布(Rollout)必须遵守a6“容器集群部署且每次新版本先走Canary”的发布规则",
}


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


def kw_hit(q: str, kws: list[str]) -> int:
    ql = q.lower()
    return sum(1 for k in kws if len(k.strip()) >= 2 and k.strip().lower() in ql)


def main() -> None:
    expected_sha = INDEPENDENT_SHA_PATH.read_text(encoding="utf-8").strip().split()[0]
    actual_sha = hashlib.sha256(INDEPENDENT_PATH.read_bytes()).hexdigest()
    assert actual_sha == expected_sha, "Frozen independent.jsonl hash changed!"

    disagreements_raw = json.loads(DISAGREEMENTS_RAW_PATH.read_text(encoding="utf-8"))
    out_lines = []
    for x in disagreements_raw:
        key = (x["library"], x["message_index"], x["fact_id"])
        reason = MANUAL_REASONS.get(key) or x.get("blind_note", "").strip()
        assert reason, f"Missing reason for {key}"
        row = {
            "library": x["library"],
            "message_index": x["message_index"],
            "fact_id": x["fact_id"],
            "query": x["query"],
            "fact": x["fact"],
            "original": x["original"],
            "review": x["review"],
            "reason": reason,
        }
        out_lines.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")))

    DISAGREEMENTS_OUT_PATH.write_text("\n".join(out_lines) + "\n", encoding="utf-8", newline="\n")

    # Compute task implicit lexical gap and clone cluster summary for statistics.json
    ind = {}
    for line in INDEPENDENT_PATH.read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        ind[(o["library"], o["message_index"])] = o

    buckets = {
        "t_orig_YES": {"ov": [], "kh": []},
        "t_missed_orig_NO_rev_YES": {"ov": [], "kh": []},
        "t_true_NO": {"ov": [], "kh": []},
        "all_orig_YES": {"ov": [], "kh": []},
        "all_missed_orig_NO_rev_YES": {"ov": [], "kh": []},
    }
    for n in range(1, 31):
        if n in (10, 20, 30):
            continue
        lib_id = f"lib_{n:02d}"
        raw = json.loads((RAW_DIR / f"{lib_id}.json").read_text(encoding="utf-8"))
        for idx, (kind, q, wanted) in enumerate(raw["msgs"]):
            if (lib_id, idx) == ("lib_05", 18):
                continue
            qt = token_set(q)
            wset = set(wanted)
            rset = set(ind[(lib_id, idx)]["yes"])
            uset = set(ind[(lib_id, idx)]["uncertain"])
            for fid, content, kw in raw["facts"]:
                ckt = token_set(content + " " + " ".join(kw or []))
                ov = len(qt & ckt) / len(qt | ckt) if (qt and ckt) else 0.0
                kh = kw_hit(q, kw or [])
                if fid in wset:
                    buckets["all_orig_YES"]["ov"].append(ov)
                    buckets["all_orig_YES"]["kh"].append(kh)
                    if kind == "t":
                        buckets["t_orig_YES"]["ov"].append(ov)
                        buckets["t_orig_YES"]["kh"].append(kh)
                elif fid in rset:
                    buckets["all_missed_orig_NO_rev_YES"]["ov"].append(ov)
                    buckets["all_missed_orig_NO_rev_YES"]["kh"].append(kh)
                    if kind == "t":
                        buckets["t_missed_orig_NO_rev_YES"]["ov"].append(ov)
                        buckets["t_missed_orig_NO_rev_YES"]["kh"].append(kh)
                elif kind == "t" and fid not in uset:
                    buckets["t_true_NO"]["ov"].append(ov)
                    buckets["t_true_NO"]["kh"].append(kh)

    lexical_gap = {}
    for name, vals in buckets.items():
        ovs, khs = vals["ov"], vals["kh"]
        lexical_gap[name] = {
            "n": len(ovs),
            "mean_token_jaccard": round(statistics.mean(ovs), 4),
            "mean_exact_kw_hits": round(statistics.mean(khs), 4),
            "zero_exact_kw_hit_rate": round(sum(x == 0 for x in khs) / len(khs), 4),
        }

    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    stats["implicit_task_lexical_gap"] = lexical_gap
    stats["cross_lingual_clone_clusters"] = {
        "family_household_4x_clone": {
            "libraries": ["lib_01 (zh)", "lib_21 (en)", "lib_27 (ru)", "lib_29 (ja)"],
            "note": "Same 24-slot household template translated across 4 languages (even sharing garage spot 23 in zh/en/ja, 38.5C fever, Tue/Thu lessons, Mon science club, 9pm bedtime + 20min reading).",
        },
        "backend_devops_3x_clone": {
            "libraries": ["lib_05 (zh)", "lib_22 (en)", "lib_28 (de)"],
            "note": "Same 24-slot backend engineering template across 3 languages (10min cache, Tue/Thu 10-12 release, 2 approvals, 80% coverage, Sentry >50, /docs, /healthz; lib_22 and lib_28 even share identical ticket ID ENG-412).",
        },
        "freelance_design_studio_2x_parallel": {
            "libraries": ["lib_12 (zh)", "lib_23 (en)"],
            "note": "Parallel freelance design studio rules (10% negotiation buffer, 30% rush fee, quote validity, 3-business-day feedback rule, NDA before work, portfolio client permission).",
        },
        "ops_homelab_2x_parallel": {
            "libraries": ["lib_08 (zh)", "lib_26 (en)"],
            "note": "Parallel ops/infra rules (30-day backups, quarterly restore drills, untested backup invalid, 60-day cert renewal, private registry, disk threshold alerts).",
        },
        "summary": "All 3 non-zh/en languages (ru=lib_27, de=lib_28, ja=lib_29) are 100% translations of zh/en templates; 9 of 27 training libraries (33.3%) belong to direct cross-lingual clone clusters (7 libraries in 2 exact 24-slot clones + 4 libraries in 2 thematic parallels -> 11/27 = 40.7% heavily overlapping).",
    }
    STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Clean up temporary raw json
    DISAGREEMENTS_RAW_PATH.unlink(missing_ok=True)
    print(f"Wrote {DISAGREEMENTS_OUT_PATH} ({len(out_lines)} lines)")
    print("Implicit lexical gap:", json.dumps(lexical_gap, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
