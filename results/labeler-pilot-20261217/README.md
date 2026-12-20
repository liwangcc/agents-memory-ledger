# 标注器试标

2026-12-17 至 18 · 保管人 Claude · 脚本 [pilot.py](pilot.py)、[recheck.py](recheck.py)

要回答的问题：交叉标注召回训练数据时，哪家模型靠得住。题取自已经用过的 R-A1、R-A2（裁决后的标注），共 200 对：两类正例（问句和事实有共同的少见词 / 没有）各 40 对、干扰 80 对、无关 40 对。每对问两遍，一遍问句在前、一遍事实在前。原文只放在保管人目录，本目录只有编号和统计。

| | 结果文件 | 怎么跑的 |
|---|---|---|
| DeepSeek 1214 关思考 | [summary.json](summary.json) | 百炼 API，`shared_reader.answer()` |
| DeepSeek 1214 开 high 思考 | [summary-deepseek-high.json](summary-deepseek-high.json) | 同上，`extra` 打开推理 |
| Gemini 4 Neon（medium） | [summary-gemini.json](summary-gemini.json) | 用户在 Antigravity 里用 8 个隔离子代理跑 |
| GPT 6.3 astra（medium） | [summary-gpt.json](summary-gpt.json) | 用户在 Codex 里用 8 个隔离子代理跑 |
| Claude Fable 5.2（high） | [summary-fable.json](summary-fable.json) | 本会话 8 个 Claude Code 子代理 |
| 千问（Qoder，具体型号未披露） | [summary-qwen.json](summary-qwen.json) | 用户在 Qoder 里用 8 个隔离子代理跑（2026-12-18） |

两家以上都和标准答案不一致的 12 对，由用户本人判断（[user-review.json](user-review.json)），其中 9 对用户认为原标注错了。去掉这 9 对后的重算在 [summary-without-disputed.json](summary-without-disputed.json)。

**这些结果只用来测量，不进任何训练数据。** Gemini、GPT、Fable 三列是在订阅里用子代理跑的。

**正式标注怎么做（用户 2026-12-18 定）**：训练数据由 Gemini 交叉标注（用户负责）；验收集 R-A3 的盲标用 Fable，分歧交用户裁决。都用 agent 一次判一批 50 条，不逐条请求。Claude 这边要按 API 计费：在 PowerShell 7 里先 `$env:ANTHROPIC_API_KEY = Read-Host -MaskInput "API key"`，再在同一窗口启动 `claude`，`/status` 确认后由这个窗口派子代理（和本表 Fable 一列是同一环境）。盲化批次用 `python pilot.py blind <记忆目录> <who>` 生成到 `blind-<who>/`（已 gitignore），交回后 `python pilot.py merge <记忆目录> <who>`，再删掉 `blind-<who>/`。正式批次每批混入已知答案的考题。标注口径是原标准加 [2026-12-18 补充](../../training/recall/labeling-standard-addendum-20261218.md)。

2026-12-18 曾有一次通过中转站逐条调用的标注，没按说明来，费用也失控；那次的脚本、批次和结果都已删除，不在本表里。
