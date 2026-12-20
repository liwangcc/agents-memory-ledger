# Gemini 独立交叉复核 · 第一轮

请在一个全新会话里执行。只读本页、`training/recall/labeling-standard-20261214.md` 与本页同目录的 `packet.jsonl`。不要读取原稿、作者、另一方回执、private、历史题、旧标注、模型分数或其他库。不要调用其他模型。

输入为 1,500 条已随机打散的独立配对，SHA-256 为 `5b074dda6c267dbf5adb6aceb789f2822ab542dd619d3baa449d4f83c1fd58bb`。先核对摘要。只看当前一条 query 与 document，按判断标准逐条独立写结论和一句具体可核验的理由。省掉这条会少什么字段、违反什么限制，或者为什么对象、动作、时间或状态不匹配。缺少决定性前提时标 UNCERTAIN。禁止把未明确标出的项批量当成 NO，禁止程序或关键词规则推断结论。允许程序检查编号、组装手写逐条判断、校验格式和完整性。不要试图按场景复原映射。

按输入顺序交付到 `training/recall/scenario-v1/review-01/gemini/review.jsonl`。每行只含 `pair_token`、`label`、`reason` 三个字段。token 原样保留，label 仅 YES、NO、UNCERTAIN，理由一句 1 至 280 字符。UTF-8 无 BOM，LF 行尾。可分批续写，确保 1,500 个 token 完整唯一。附 `review-manifest.md` 记明模型、可控种子或不可控、行数和回执 SHA-256 后停止。不要改写原稿或其他文件。
