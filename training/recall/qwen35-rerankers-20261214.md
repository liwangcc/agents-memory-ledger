# 现成的 Qwen3.5 0.8B reranker：调研和零样本量法

2026-12-14 · Claude 整理 · 只查了公开资料，模型都没下载、没量过。

用途：召回精排如果再试 0.8B，换一个已经会做 yes/no 判断的底座，不再从 `Qwen3.5-0.8B-Base` 起步。

## 1. 以前的 0.8B 是什么

- 9 个 `*-q35-0.8b-*` run 的底座全是 `Qwen/Qwen3.5-0.8B-Base`，revision `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`。它不是 reranker，也不是指令版。
- 召回和 mixed 都只训 `q_proj`、`v_proj`。Qwen3.5 的 24 层里只有 6 层是全注意力，一共命中 12 个模块，18 层线性注意力完全没训。all-linear（186 个模块）只在提醒 v2 上试过，召回没试过。
- 思考开关不是原因。我们只读一个位置的 yes/no logit，结尾写死空思考块（`managed_server.py` 的 `_JUDGE_TAIL`），训练和推理用逐字相同的提示词。

## 2. 社区现有的（Hugging Face，2026-12-14 查）

Qwen 官方没有 Qwen3.5 的 reranker，官方的仍是 Qwen3-Reranker 0.6B/4B/8B。

| 模型 | 发布 | 许可 | 说明 |
|---|---|---|---|
| `srpone/zoowork-instinct-reranker-0.8b` | 2026-11-15 | Apache-2.0 | **首选**。同系列有 2b、4b。论文 arXiv 2612.00868 |
| `anonymouscode/instinct-reranker-0.8b` | 2026-12-14 | Apache-2.0 | 同一个模型，论文审稿用的匿名副本 |
| `infgrad/Prism-Qwen3.5-Reranker-0.8B` | 2026-04-26 | MIT | 备选。同系列有 2B、4B、9B。论文 arXiv 2604.23734 |
| `grimmjoww578/Prism-…-0.8B-GGUF`、`pty819/prism-…-optiq-5bpw-cal24` | | | Prism 的量化版 |
| `tomaarsen/…doodles…`、`kwondw/…doodles…` | | | 图文涂鸦匹配的演示，不相关 |

## 3. 为什么首选 Instinct

**格式和侧车逐字对得上。**
- 系统提示与 `_JUDGE_HEAD` 相同。
- 用户段是 `<Instruct>: …\n<Query>: …\n<Document>: …`，和 `reranker_prompt.pair_prefix` 一样。
- 它用 `apply_chat_template(..., enable_thinking=False)`；Prism 的模型卡显示 Qwen3.5 这样渲染出的结尾是 `<|im_start|>assistant\n<think>\n\n</think>\n\n`，和 `_JUDGE_TAIL` 相同（Instinct 下载后要再核一次）。
- 它按任务指令打分，strict 读法可以原样当指令传入。

**它针对的正是"排第一却打低分"。** 论文把重点放在 0.5 固定门槛上的判断。和 Qwen3-Reranker-0.6B 比：

| 指标 | Instinct 0.8B | Qwen3-Reranker-0.6B | 出处 |
|---|---:|---:|---|
| 拒答（没有答案时的平衡准确率） | 73.9 | 64.7 | 论文表 9、模型卡 |
| 选出集合的 F1 | 60.1 | 53.0 | 论文表 9（模型卡写 64.4 对 57.9，口径不同） |
| ECE（校准误差，越低越好） | 0.10 | 0.26 | 论文表 2 |
| 无答案列表的 AUROC | 0.73 | 0.72 | 论文表 2 |
| 九类基准排序均分 | 63.14 | 57.49 | 模型卡 |
| MIRACL（12 种语言） | 72.56 | 74.14 | 模型卡；附录 D.1 说差 1.58 显著 |

**训练配方值得借鉴。**
- 打分仍是 σ(yes−no)。损失由三部分组成：对 σ(yes−no) 的软目标二分类交叉熵，作用是固定绝对分数，α=½；16 个候选的组内交叉熵；成对 logistic。没有用整词表交叉熵。
- LoRA r=32、α=64，训所有线性层。最后把 4 个种子的权重平均。
- 消融结果：去掉固定绝对分数的那一项，重训之间最佳门槛的漂移会大 3 到 6 倍。这和 12-13 分数诊断里新旧模型的现象一致（见 `benchmarks/results/task-v2/score-diagnosis-20261213/README.md`）。

## 4. 风险和待确认

- **中文**：论文和模型卡都没列出中文训练数据，MIRACL 低于 0.6B。Prism 的模型卡写着以中英文为主，这是 Prism 的优点。
- **打分口径**：Instinct 把 `yes`、`Yes`、` yes`、` Yes` 的概率合并（no 同理），我们只读单个 `yes`/`no`。
- **加载**：它是在 `Qwen/Qwen3.5-0.8B`（指令版，多模态）上合并的权重，要确认 `lora.load_base` 没有 missing keys。它的发布说明自己写着"HF 和 vLLM 的一致性校验还没做完"，bf16 填充会让分数变动约 1e-3。
- **提醒 adapter 会受连带**：侧车在一个底座上挂召回和提醒两个 LoRA（`shared_base.py`）。换召回底座，要么在新底座上重训提醒，要么同时加载两个底座。
- **延迟**：线性注意力层不能共享前缀（`judge_scores` 里已经绕开），Windows 原生下没有 fla 内核时可能很慢。0.8B 在 Windows 原生下的延迟一直没量过。
- **公式系数**：`judged_recall` 的系数是按 0.6B 拟合的，换模型要重定；以前重拟合在 J-H 上不可靠。

**Prism 排第二的原因**：它的指令写死成"判断是否相关"，答 yes 以后还会接着写贡献和证据，换成我们的 strict 指令会偏离它的训练分布。它没有判定或校准方面的数字。LAMAR（arXiv 2607.22042）的表里，它和 Qwen3-Reranker-0.6B 大致打平。

## 5. 建议的零样本量法（只用 dev）

1. **下载和核对。** 记录 revision 和 safetensors 的 SHA-256。`lora.load_base` 不报 missing keys；`lora.Answers(base, "v4")` 通过 yes/no 单 token 检查；渲染一次 chat template，确认结尾和 `_JUDGE_TAIL` 逐字相同。
2. **内部 dev 对比。** 照 `score-diagnosis-20261213/collect.py` 的做法，给 2,932 对内部 dev 加一臂（Instinct 原样，不挂 adapter），再跑同目录的 `diagnose.py`：
   - 三组对比：同一问题两条记忆的 68 题、同一记忆两个问题的 170 组、J-dev 目标排第一的 135 题。
   - 限制误召（123 道无需记忆的题里最多 10 道给全文）时最多命中多少。旧模型 119 题，新模型 111 题。
3. **J-dev 258 题。** 按 `judged_recall` 原规则跑。同时报两种：原系数；只调统一门槛。
4. **两种打分口径都报。** 主口径是我们的单 token yes−no，和侧车一致；另报 Instinct 自己的合并口径，看差多少。
5. **资源。** 记 CUDA 峰值显存和 p50/p95 延迟；Windows 原生能量的话另记。
6. 不碰 J-H、J-T 和 K-A 系列。`benchmarks/judge.py` 的 `main` 会顺带打 J-H、J-T，零样本这一轮另写一个只取 dev 的小脚本。

Prism 可以作为第二臂一起量，strict 指令和它自带的指令各报一次。

## 6. 零样本有戏以后再训

- 在它上面训 task-v2。训练时一次只变一个量。
- 可以顺带对照"召回损失只换成 yes/no 两词二分类交叉熵"。本仓库在召回上从没单独量过这个变量；提醒 v2 那次是损失和学习率曲线一起换的。

## 来源

- https://huggingface.co/srpone/zoowork-instinct-reranker-0.8b
- https://huggingface.co/anonymouscode/instinct-reranker-0.8b
- https://arxiv.org/abs/2612.00868 ，正文 https://arxiv.org/html/2612.00868
- https://github.com/SerendipityOneInc/instinct-reranker
- https://huggingface.co/infgrad/Prism-Qwen3.5-Reranker-0.8B
- https://arxiv.org/html/2604.23734
- https://arxiv.org/pdf/2607.22042
- Hugging Face 模型搜索：`search=reranker-0.8b`、`search=qwen3.5-reranker`、`filter=base_model:finetune:Qwen/Qwen3.5-0.8B&pipeline_tag=text-ranking`
