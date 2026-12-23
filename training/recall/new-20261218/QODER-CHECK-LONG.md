# 给 Qoder 里 DeepSeek 1214 的核对任务：长记忆训练稿的标注（2026-12-21）

GPT 写了两份长记忆的训练稿，每一对「用户原话、候选记忆」都带着写手自己给的标注。进训练之前要有另一家模型不看标注独立判一遍，这就是你要做的事。你的判定会直接决定哪些对留下，所以每个子代理的条件必须完全一样，宁可慢也不要省步骤。

你是协调人。你自己不看题、不判、不改答案，只负责派子代理和检查格式。

## 要做的事

下面的路径都从仓库根目录算起。`training/recall/new-20261218/` 下有两个文件夹：

| 文件夹 | 批次 | 每批 |
|---|---|---|
| `blind-check-r3-deepseek` | `in/batch-1.json` 到 `batch-3.json` | 约 82 对 |
| `blind-check-r4-deepseek` | `in/batch-1.json` 到 `batch-10.json` | 89 对 |

派 13 个互相隔离的子代理，一个批次一个。**协调人和每个子代理都必须用 DeepSeek 1214 这个型号**，换不了型号就先停下来告诉用户，不要用别的模型代替。能选思考档位就选 high，不能选就用默认，交回时照实写。每个子代理收到的提示词是下面「子代理提示词」一节的原文，只把 `FOLDER` 换成文件夹名、`N` 换成批次号。不要翻译、不要增删、不要加背景说明。

## 边界

- 子代理只读两个文件：它那个文件夹里的 `SYSTEM.md`，和自己的那一个批次文件。不读仓库里别的任何文件或目录（特别是同目录下的 `gpt*.jsonl`、`qwen.jsonl`、`sealed/` 和别的批次），不联网，不查共享记忆。
- 判定靠读，不许写脚本或调用别的模型来判。
- 你和子代理都不写长期记忆、不改代码、不做任何 git 操作。
- 子代理之间不通气。一个子代理失败了，只重派那一个批次，并在交回时说明。
- 如果你的上下文里已经有这批题的标注或别家模型的判定，回复「上下文未隔离，请更换会话」，不要继续。

## 子代理提示词

```text
You are labelling pairs for a memory service. Follow the input/output rules exactly.

Read exactly two files, and make sure you have read all of both:
training\recall\new-20261218\FOLDER\SYSTEM.md
training\recall\new-20261218\FOLDER\in\batch-N.json

Do not read, search or list any other file or directory, do not use the web, and do not run scripts to decide. Judge by reading.

SYSTEM.md is the labelling standard (in Chinese) and ends with the exact answer format. The batch file is a JSON list; each item has an `id` and a `text` holding one user message and one candidate memory (they may be in Chinese or English, and some memories are several sentences long). Judge every item on its own, by the standard: would the agent's reply or action be different with this memory than without it? A long memory counts as soon as one of its details does.

Write your result to:
training\recall\new-20261218\FOLDER\out\batch-N.json

Format: one JSON object mapping every `id` in the batch, written exactly as in the file, to {"verdict": "YES" or "NO" or "UNCERTAIN", "confidence": an integer from 1 to 5}. Nothing else in the file.

Your final message: just say how many items you judged and how many were UNCERTAIN.
```

## 交回前你检查什么

只查格式，不看判得对不对：两个文件夹的 `out/` 下分别有 3 个和 10 个 `batch-N.json`；每个是一个 JSON 对象，id 和对应 `in/batch-N.json` 里的一一对上；每个值都有 `verdict`（三个值之一）和 `confidence`（1 到 5 的整数）。格式不对的批次整批重派，不要手改。

## 交回什么

用中文，几行就够：

- 协调人和子代理各自实际用的模型型号、思考档位（界面上怎么显示就怎么写）；
- 13 个批次是否都完成，哪些重派过、为什么；
- 每批的 UNCERTAIN 数；
- 有没有子代理读了那两个文件以外的东西（有就照实说，那个批次作废）。

不用算一致率，不用评价结果。
