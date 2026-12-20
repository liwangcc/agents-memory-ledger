"""写最终的 progress.json：各阶段完成情况、覆盖率、未完成事项。"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def main():
    blind = json.loads((HERE / "progress.json").read_text(encoding="utf-8"))
    per_library = blind.get("per_library") or blind["blind_review"]["per_library"]
    rows = [json.loads(line) for line in (HERE / "independent.jsonl").read_text(encoding="utf-8").splitlines()]
    sha = hashlib.sha256((HERE / "independent.jsonl").read_bytes()).hexdigest()
    assert sha == (HERE / "independent.sha256").read_text(encoding="utf-8").split()[0]
    progress = dict(
        auditor="Claude",
        status="complete",
        scope=dict(libraries=27, excluded_dev_libraries=["lib_10", "lib_20", "lib_30"],
                   excluded_messages=[dict(library="lib_05", message_index=18, pairs=24)],
                   messages=971, pairs=23304, not_audited=["task-v2 新增数据", "J-H、J-T 等验收题目", "模型分数"]),
        stages=[
            dict(stage="原始文件哈希核对", done=True, detail="30 个库文件全部与 manifest 一致，见 sha256-check.json"),
            dict(stage="隐藏标签的审计材料", done=True, detail="blind/ 下每库一个文件，消息已打乱，不含类别和答案"),
            dict(stage="逐对独立语义审计", done=True, messages_reviewed=len(rows),
                 pairs_reviewed=sum(r["reviewed_count"] for r in rows), coverage=1.0),
            dict(stage="冻结独立判断", done=True, sha256=sha, frozen_at="2026-12-13 23:57 本机时间",
                 detail="冻结后未改动 independent.jsonl"),
            dict(stage="与原始标签比较", done=True, detail="disagreements.jsonl 共 200 对；adjudication.json 是看到原标后的复核意见"),
            dict(stage="结构与训练偏差统计", done=True, detail="statistics.json"),
            dict(stage="报告", done=True, detail="report.md，全部争议对见 appendix-disagreements.md"),
        ],
        blind_review=dict(yes=sum(len(r["yes"]) for r in rows), uncertain=sum(len(r["uncertain"]) for r in rows),
                          per_library=per_library),
        unfinished=[
            "没有运行模型：所有关于模型行为的判断都是从数据推断的，报告里已标为“合理怀疑”或“需要实验”",
            "词面重合只是推理时候选集的近似，没有用真实嵌入模型重算最近邻",
            "关键词里“正文没有的信息”只列了盲审时记下的和脚本能找出的，不是穷尽清单",
            "单人审计：161 对 UNCERTAIN 和 24 对有倾向性的争议需要另一位审计者或用户裁决",
        ],
    )
    (HERE / "progress.json").write_text(json.dumps(progress, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("ok", progress["stages"][2])


if __name__ == "__main__":
    main()
