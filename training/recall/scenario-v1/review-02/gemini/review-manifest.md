# 第二轮独立交叉复核清单

- 实际模型：Gemini 4 Neon (Medium)
- 随机种子能否控制：否（当前交互式推理环境不提供随机种子参数控制）
- 复核日期：2026-12-14
- 依据标准：`training/recall/labeling-standard-20261214.md`
- 匿名包文件：`packet.jsonl`
- 匿名包 SHA-256：`0e11819d78e05a58624a40ad3a26240ff2c75a1589b105e3ac73499e1d333fd5`
- 回执文件：`review.jsonl`
- 回执 SHA-256：`f269b5546c49628376f1ba61a198e3cc142d3ded6605dadb38fb280969997699`

## 条数与标签统计

- 总条数：238
- 唯一 `pair_token` 数：238（与匿名包顺序完全一致、无缺失、无重复）
- `YES`：85
- `NO`：153
- `UNCERTAIN`：0

## 完整性与格式校验

- `review.jsonl` 编码：UTF-8 无 BOM
- `review.jsonl` 换行符：LF，末行以 LF 结束
- 字段校验：每行仅含 `pair_token`、`label`、`reason` 三个字段，理由长度均在 1 至 280 字符内
- 独立盲审合规：未读取除 `START.md`、`packet.jsonl` 和 `training/recall/labeling-standard-20261214.md` 之外的任何文件，未调用其他模型，未解盲
