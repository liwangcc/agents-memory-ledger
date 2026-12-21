# 给 Qoder 里 DeepSeek 1214 的排序任务：本地小模型排错的 211 道题（2026-12-21）

要做的事：在三十多条相似的候选记录里，把真正含答案的那一条排到第一。这批题来自新写的长对话训练库，是本地小模型排错的那一部分。你的排序用来复核写手标的答案，结果会进训练数据，所以每个子代理的条件必须完全一样，宁可慢也不要省步骤。

你是协调人。你自己不看题、不排序、不改答案，只负责派子代理和检查格式。

## 要做的事

仓库根目录是 `C:\aiprojects\agents-memory-ledger`。`training/runs/teacher-20261220/work/` 下有 11 个批次文件，`long3-batch-00.json` 到 `long3-batch-10.json`，前 10 个各 20 道题，最后一个 11 道。

派 11 个互相隔离的子代理，一个批次一个。**协调人和每个子代理都必须用 DeepSeek 1214 这个型号**，换不了型号的话先停下来告诉用户，不要用别的模型代替。能选思考档位就选 high，不能选就用默认，交回时照实写。每个子代理收到的提示词是下面「子代理提示词」一节的原文，只把两处 `NN` 换成它的批次号（00 到 10）。不要翻译、不要增删、不要加背景说明。

## 边界

- 子代理只读自己的那一个批次文件。不读仓库里别的任何文件或目录（特别是 `training/recall/long-20261220/`、`results/` 和 `work/` 下的其他内容），不联网，不查共享记忆。
- 排序靠读，不许写脚本或调用别的模型来排。
- 你和子代理都不写长期记忆、不改代码、不做任何 git 操作、不动 `work/` 下别的目录。
- 子代理之间不通气。一个子代理失败了，只重派那一个批次，并在交回时说明。
- 如果你的上下文里已经有这批题的答案、别家模型的排序结果或标注，回复「上下文未隔离，请更换会话」，不要继续。

## 子代理提示词

```text
You are ranking memory candidates for retrieval quality. This is a measurement, so follow the input/output rules exactly.

Read exactly one file, and make sure you have read all of it:
C:\aiprojects\agents-memory-ledger\training\runs\teacher-20261220\work\long3-batch-NN.json

Do not read, search or list any other file or directory (not the rest of that folder, not any repository), do not use the web, and do not run scripts to do the ranking. Judge by reading.

The file is a JSON list of questions. Each has an `id`, a `question`, and `candidates`: numbered records (`n`, `text`) from one long two-person conversation (the questions and records may be in Chinese or English). Each record starts with the date it was said, then the speaker; some end with a short restatement.

For each question, pick the 5 candidates most likely to be the record that contains the evidence needed to answer the question, best first. The record that actually states the answer beats one that only mentions the same topic. For "when" questions, the evidence is the record where the event is told, and its date and relative words ("last week", "yesterday") are what fix the answer. Always give exactly 5 distinct numbers per question, even if you are unsure. Candidate numbers restart at 1 for every question; only use numbers from that question's own list.

Write your result to:
C:\aiprojects\agents-memory-ledger\training\runs\teacher-20261220\work\long3-qoder-deepseek\answer-NN.json

Format: one JSON object mapping each question `id` to its list of 5 candidate numbers, e.g. {"abc123": [7, 2, 19, 4, 11]}. Every id in the batch must appear, written exactly as in the file. Nothing else in the file.

Your final message: just say how many questions you answered and how many were hard to decide.
```

## 交回前你检查什么

只查格式，不看内容对不对：`work/long3-qoder-deepseek/` 下有 `answer-00.json` 到 `answer-10.json` 共 11 个文件；每个是一个 JSON 对象，题号和对应批次文件里的 `id` 一一对上（前 10 个各 20 个，最后一个 11 个）；每题正好 5 个互不相同的整数，都不超过那道题的候选条数。格式不对的批次整批重派，不要手改。

## 交回什么

用中文，几行就够：

- 协调人和子代理各自实际用的模型型号、思考档位（界面上怎么显示就怎么写）；
- 11 个批次是否都完成，哪些重派过、为什么；
- 子代理各自报的「难定」题数；
- 有没有子代理读了批次文件以外的东西（有就照实说，那个批次作废）。

不用算分，不用评价结果。分数由保管人拿答案文件去算。
