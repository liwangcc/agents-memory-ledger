# 给第二轮试写的长对话库打分：看小模型在上面错多少（2026-12-21）

这份任务书原样交给操作远程 3080 的 Gemini。是一次小的测量，不训练、不改代码库里的产品文件、不提交。

## 为什么做

第一轮试写的 4 个库太容易：你 12 月 20 日打的分算下来，底座 184 道只排错 8 道，找不出几道错题。写手照改过的说明写了第二轮（`training/recall/long-20261220/pilot2/`），同一类事同一个人发生好几次，干扰轮更像答案。这次用同样的四个模型、同样的办法再打一遍，看小模型的错误率有没有上来。办法、环境和上次完全相同，只换输入和输出的文件名。

## 做什么

输入是 10 个文件：`training/runs/teacher-20261220/work/long2-batch-00.json` 到 `long2-batch-09.json`（不入库），合起来 184 道题。每个文件是一个列表，每项是一道题：`id`、`question`、`candidates`（35 条，每条有序号 `n` 和正文 `text`，顺序已打乱，不含标注）。

用下面四个模型，各自给每道题的 35 条候选打分，问句配候选正文，候选正文原样当文档，不加关键词、不加日期前缀：

| 名字 | 模型 |
|---|---|
| `base` | Instinct 2B 底座，BF16，不挂适配器，strict 读法（照 `training/runs/group-20261220/score_group.py` 的打分路径） |
| `e2` | 同一底座挂线上第二轮适配器 `models/instinct-2b/adapter-24l-e2.safetensors` |
| `g2` | 同一底座挂 12 月 20 日冻结的 G2 第三轮 `training/runs/judge-instinct-2b-20261220-2/epoch-3/instinct.safetensors` |
| `hs` | 原版 hs-rerank-1，FP32（照 `wide_judge.CrossEncoder` 的读法） |

在远程 3080 上跑，不用本机显卡，不要停本机的日常服务。一个进程只加载一个模型。3080 上有别的作业在跑就停下来报给用户。

要带过去的东西照 Codex 12 月 20 日的办法导出并核哈希（`training/runs/group-20261220/remote_int8.py`、`results/recall-candidates-20261220/transfer.json`）：输入文件、两个适配器、打分用到的源码。3080 上已有的 2B 底座先核哈希再用。hs-rerank-1 用 `wide_judge._FILES` 里钉的那四个文件的哈希核对，本机副本在哪由用户告诉你。连 3080 的办法也由用户告诉你；地址、账号、密钥不写进仓库、脚本、日志或回报。

Codex 同时在这个仓库里工作：你只写 `training/runs/teacher-20261220/work/` 下的结果文件，不碰别的改动。这个会话不写长期记忆，以后不参与任何验收集的出题或标注。

## 交回什么

一个文件 `training/runs/teacher-20261220/work/long2-scores.json`（第一轮的 `long-scores.json` 留着不动）：

```json
{"base": {"<题的 id>": [35 个原始分，顺序和 candidates 相同]}, "e2": {...}, "g2": {...}, "hs": {...}}
```

四个模型都要覆盖全部 184 道题，每题正好 35 个有限的数。再用几行字说：每个模型的耗时、有没有失败或重跑、2B 在 3080 上走的是不是参考实现。

不用算对错（标注不在你这里），不要读 `training/recall/long-20261220/pilot/` 里的标注字段来自己算，不要把题目或候选的原文贴进回报。
