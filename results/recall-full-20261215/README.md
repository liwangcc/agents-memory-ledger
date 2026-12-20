# 2026-12-15 全层 LoRA 验证

[对照表和结论](../../models/instinct-2b/EVALUATION.zh-CN.md) · [启用与回滚](../../models/instinct-2b/README.zh-CN.md)

[预定方案](plan.json) · [三轮回执和权重](2b/) · [开发集、398 题和服务统计](report.json) · [等噪声预算探索](budget.json) · [校验清单](sha256.json)

在保留本地前轮输入与回执的工作区根目录运行 `python -B results/recall-full-20261215/verify.py` 可复核 56 个文件。训练和 3080 验证沿用上一轮的 prefix.py、fit.py、val.py、quant.py 和 run.sh，远端工作目录单独建立。Windows 低显存版用 windows_eval.py 和 windows_ext.py 复核。w8-first 是保留的早期尝试，向量和提醒也缩小了批次，正式对照改用 w8-four。报告中的五组服务都使用相同的合成题和展示规则。
