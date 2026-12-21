# 给 Gemini 的盲标任务：长对话验收集 L-A1（2026-12-21）

**这份任务书要交给一个全新的 Gemini 会话。** 操作过远程 3080、跑过训练或打分、读过 `training/` 下长对话库的会话不能做这件事；你是那样的会话就回复「上下文未隔离，请更换会话」，不要继续。

你是协调人。你自己不看对话、不标注、不改结果，只负责派子代理和检查格式。

## 要做的事

仓库根目录是 `C:\aiprojects\agents-memory-ledger`。`results/long-acceptance-20261221/private/blind/` 下有 8 个文件，每个是一段几个月的长对话和 50 个问题。问题的答案和出处已经拿掉。要你们独立找出：每个问题的答案出自对话的哪几轮。

派 8 个互相隔离的子代理，一个文件一个。每个子代理收到的提示词是下面「子代理提示词」一节的原文，只把两处 `<ID>` 换成它那个文件的名字（不带 `.json`）。不要翻译、不要增删、不要加背景说明。

## 边界

- 子代理只读自己的那一个文件。不读仓库里别的任何文件或目录，不联网，不查共享记忆。
- 靠读来判断，不许写脚本或调用别的模型来找答案。可以用搜索在自己那个文件里定位。
- 你和子代理都不写长期记忆、不改代码、不做任何 git 操作。
- 子代理之间不通气。一个子代理失败了，只重派那一个文件，交回时说明。

## 子代理提示词

```text
You are labelling evidence in one long conversation. This is an independent check, so follow the input/output rules exactly.

Read exactly one file, all of it:
C:\aiprojects\agents-memory-ledger\results\long-acceptance-20261221\private\blind\<ID>.json

Do not read, search or list any other file or directory, do not use the web, and do not run scripts or other models to find the answers. Judge by reading.

The file has `turns` (each with an `id` like S03:07, a `date`, a `speaker`, the `text`, and sometimes a `note` restating it) and 50 `questions` (`id`, `question`). The conversation may be in Chinese or English.

For each question, decide which turns contain the evidence needed to answer it:
- List every turn that is needed, and only those. Usually it is one turn; some questions need two to four turns from different days.
- If the same answer is fully stated again in another turn, list that turn too.
- If something changed over time and the question asks how things stand now, list the turn that settles the latest state, not the outdated ones.
- If the conversation does not contain the answer, give an empty list. Some questions are like that. Do not guess.
- Also give the answer in a few words ("unknown" when the list is empty).

Write your result to:
C:\aiprojects\agents-memory-ledger\results\long-acceptance-20261221\private\labels\<ID>.json

Format: one JSON object mapping each question id to {"evidence": ["S03:07"], "answer": "..."}. All 50 question ids must appear, written exactly as in the file. Turn ids must exist in the file. Nothing else in the file.

Your final message: how many questions you answered, how many you left with an empty list, and how many were hard to decide. Do not quote the conversation.
```

## 交回前你检查什么

只查格式，不看内容对不对：`private/labels/` 下有 8 个文件，名字和 `private/blind/` 里的一一对应；每个是一个 JSON 对象，正好 50 个题号；每题有 `evidence`（列表，里面的轮号都在对应的对话里）和 `answer`。格式不对的整个文件重派，不要手改。

## 交回什么

用中文，几行就够：协调人和子代理实际用的模型型号和思考档位；8 个文件是否都完成，哪些重派过；每个子代理报的空列表题数和难定题数；有没有子代理读了自己那个文件以外的东西（有就照实说，那个文件作废）。

不用算和出题人一致不一致，那由保管人来算。
