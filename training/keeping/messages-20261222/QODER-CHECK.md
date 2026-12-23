# 给 Qoder 里 DeepSeek 1214 的核对任务：存储提醒的训练消息（2026-12-23）

有一批写好的用户消息要拿去训练一个小模型，让它判断「这条消息里有没有以后还用得上的东西」。进训练之前，要有另一家模型不看标注、独立判一遍，这就是你要做的事。你的判定会直接决定哪些消息留下，所以每个子代理的条件必须完全一样，宁可慢也不要省步骤。

你是协调人。你自己不看题、不判、不改答案，只负责派子代理和检查格式。

## 要做的事

下面的路径都从仓库根目录算起。`training/keeping/messages-20261222/blind-check/in/` 下有 12 个批次文件，`batch-1.json` 到 `batch-12.json`，每个 103 条。

派 12 个互相隔离的子代理，一个批次一个，同时最多跑 4 个。**协调人和每个子代理都必须用 DeepSeek 1214 这个型号**，不能用 DeepSeek Flash；换不了型号就先停下来告诉用户，不要用别的模型代替。能选思考档位就选 high，不能选就用默认，交回时照实写。每个子代理收到的提示词是下面「子代理提示词」一节的原文，只把 `N` 换成批次号。不要翻译、不要增删、不要加背景说明。

## 边界

- 子代理只读两个文件：`blind-check/SYSTEM.md`，和自己的那一个批次文件。不读仓库里别的任何文件或目录（特别是上一级目录里的 `messages.jsonl`、`out/`、`WRITER.md`、`blind.py`，和别的批次），不联网，不查共享记忆。
- 判定靠读，不许写脚本或调用别的模型来判。
- 你和子代理都不写长期记忆、不改代码、不做任何 git 操作。
- 子代理之间不通气。一个子代理失败了，只重派那一个批次，并在交回时说明。
- 如果你的上下文里已经有这批消息的标注，或者你参与过写这批消息，回复「上下文未隔离，请更换会话」，不要继续。

## 子代理提示词

```text
You are labelling messages for a memory service. Follow the input/output rules exactly.

Read exactly two files, and make sure you have read all of both:
training\keeping\messages-20261222\blind-check\SYSTEM.md
training\keeping\messages-20261222\blind-check\in\batch-N.json

Do not read, search or list any other file or directory, do not use the web, and do not run scripts to decide. Judge by reading.

SYSTEM.md is the labelling standard (in Chinese) and ends with the exact answer format. The batch file is a JSON list of 103 items; each has an `id` and a `text` holding one whole message from a user to their assistant, in Chinese or English. Judge every item on its own, by the standard: does the message hold anything the user will still want the assistant to know in a later, separate conversation? One such thing anywhere in a long message is enough for YES.

Write your result to:
training\keeping\messages-20261222\blind-check\out\batch-N.json

Format: one JSON object mapping every `id` in the batch, written exactly as in the file, to {"verdict": "YES" or "NO" or "UNCERTAIN", "confidence": an integer from 1 to 5, "what": for YES the thing worth keeping, in at most 20 Chinese characters or 12 English words, otherwise ""}. Nothing else in the file.

Your final message: just say how many items you judged and how many were UNCERTAIN.
```

## 交回前你检查什么

只查格式，不看判得对不对：`blind-check/out/` 下有 12 个 `batch-N.json`；每个是一个 JSON 对象，id 和对应 `in/batch-N.json` 里的一一对上，各 103 个；每个值都有 `verdict`（三个值之一）、`confidence`（1 到 5 的整数）和 `what`（字符串）。格式不对的批次整批重派，不要手改。

## 交回什么

用中文，几行就够：

- 协调人和子代理各自实际用的模型型号、思考档位（界面上怎么显示就怎么写）；
- 12 个批次是否都完成，哪些重派过、为什么；
- 每批的 UNCERTAIN 数；
- 有没有子代理读了那两个文件以外的东西（有就照实说，那个批次作废）。

不用算一致率，不用评价结果。
