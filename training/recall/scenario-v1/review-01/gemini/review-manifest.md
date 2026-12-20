# Gemini 独立交叉复核 · 第一轮回执清单

- **模型**：Gemini 4 Neon (Medium)（同模型独立逐条复核，未调用其他模型）
- **随机种子**：不可控（当前托管会话接口不提供可控随机种子）
- **判断标准**：`training/recall/labeling-standard-20261214.md`
- **输入文件**：`training/recall/scenario-v1/review-01/gemini/packet.jsonl`
  - **输入行数**：1500
  - **输入 SHA-256**：`5b074dda6c267dbf5adb6aceb789f2822ab542dd619d3baa449d4f83c1fd58bb`
- **回执文件**：`training/recall/scenario-v1/review-01/gemini/review.jsonl`
  - **回执行数**：1500
  - **回执 SHA-256**：`20c8c11098a598364344c002ccf0c8fcbb8dadfb48d5f50a789c7ce234d164d9`
  - **编码与行尾**：UTF-8 无 BOM，LF 行尾
  - **完整性校验**：1,500 个 `pair_token` 与输入逐行一致、完整且唯一；每行仅含 `pair_token`、`label`、`reason` 三字段；理由长度 23–63 字符（均在 1–280 字符内）
  - **标签统计**：`YES` 504、`NO` 996、`UNCERTAIN` 0
