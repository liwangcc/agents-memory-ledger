# Agents’ Memory Ledger

[English](README.md) | **简体中文**

> [!NOTE]
> **项目状态（WIP）：** 本项目仍在持续开发中，尚未完全做完（例如下一代长对话精排重训、macOS 全链路验收等仍在进行中）。
> **已下架配置清理：** 旧版 `standard` 0.6B 召回档（`Qwen3-Reranker-0.6B` / `models/recall-lora`）、4 层 Instinct 2B 适配器（`adapter.safetensors`）以及保存提醒体系（`models/keep-lora`、`models.reminder`、`models.decision`）已连同其测试一并从仓库下架。
> **从旧版升级：** 旧的 `memory.toml` 不用改，照常能用。原来开着 0.6B 精排的，升级后先不带精排运行，召回会多出一些不相干的内容；RTX 30 系及更新、≥4 GB 显存的 N 卡重新运行一次 `install.ps1 -Full` 就换成 Instinct 2B，`agents-memory-ledger doctor` 也会提示。

**给 AI 编码助手用的本机长期记忆：记得你说过的，不拿过时的规则坑你，换个 Agent 也认得你，而且每轮只递上真正用得上的那几条。**

常见做法要么把越写越长的 `MEMORY.md` / `CLAUDE.md`、整个 Markdown 笔记库塞进每轮上下文，要么不管有没有用，都塞最像的 5 条。Ledger 把精炼、带版本号的事实存在本机一个 SQLite 账本里；每轮对话前，由本地小侧车（**BGE-M3** + 带随仓 24 层 LoRA 的 **Instinct 2B INT8**）判断哪些事实值得交给模型，一条都不值得时就保持安静。

[当前默认配置与选型指南](#当前默认配置与不同配置怎么选) · [实测跑分与验收记录](#实测跑分与验收记录) · [一键完整安装（`-Full`）](#安装推荐bge-m3--instinct-2b-int8) · [客户端兼容表（7 家 Agent）](#客户端兼容表) · [下载源码 ZIP](https://github.com/liwangcc/agents-memory-ledger/archive/refs/heads/main.zip)

![Agents' Memory Ledger 公开题集（LoCoMo 10 段、LongMemEval-S）与 120K 真实代码抗毒化横评](docs/images/public-benchmarks-comparison.zh-CN.svg)

---

## 为什么用 Ledger？

### 不添乱

推送式记忆每一轮都要占上下文，而被召回的偏偏是「看起来相关」的那些，最容易把模型带偏。

- 在第三方检索精度基准 [PrecisionMemBench](#2-第三方检索精度基准precisionmembench) 上（多给一条无关记忆，这道题就算错），默认 Ledger（2B INT8）在 13 个系统里排第二：单轮 **54/77**、会话 **5/12**，仅次于出题方自己的系统；Hindsight 11/77、Mem0 和 Zep 各 9/77，会话题都是 0。77 道题里 Hindsight 一共多给了 **1,013 条**，Ledger 2B INT8 只多给了 **15 条**。（本机实测，非官方榜单成绩。）
- 在 LoCoMo 全 10 段上（所有方案用同一个读者，噪声按 tokens 计）：
  - 默认 2B INT8 带进来的非证据内容只有对手的 **19%–25%**（每道证据题 50 tokens，对手 204–262）。
  - 没把握就不说话。LongMemEval-S 里本该拒答的 30 题，Ledger 有 **23 题一条都没注入**（12 月 16 日量的）；对手 30 题全都塞满 5 条。

### 不坑你

看起来对、其实错的记忆比没有记忆更糟：兄弟模块的配置、后来被改掉的规则。在十几万 token 的真实代码库实战里（30 题，DeepSeek `xhigh`），最后把错误规则写进代码的题数：Ledger **3** 题，Hindsight-local 6 题，Obsidian MOC 9 题；通过数 Ledger **20 / 30**（Hindsight-local 19，Obsidian 17，无记忆 14，只给标准事实的上限 25）。

规则改了就原地修订同一条事实、保留版本历史，模型拿到的就是现行的那一条，而不是两条互相矛盾、让它自己去猜。

### 跟着你走：跨对话、跨 Agent、跨硬件

- **跨对话、跨语言**：告诉 Claude Code「这个项目的回归测试要用独立数据库」，下次新开对话聊测试，哪怕换了说法、换了语言，它在第一句回答前就已经想起这条规则。
- **跨 Agent**：**Codex、Claude Code、Hermes、Antigravity、OpenCode、DeepSeek Harness、ZCode** 共用同一个本机服务与事实库。在 Hermes 里改了截止日期，Codex 下次工具返回时就收到更正；拿旧版本回写会被乐观锁（`rev`）拦下。
- **跨硬件，全程本机**：RTX 30 系及更新、≥4 GB 显存的 N 卡默认跑 [Instinct 2B INT8](models/instinct-2b/README.zh-CN.md)（4060 Laptop 实测显存峰值约 3.1 GiB）；≥6 GiB 可选 `instinct-2b-bf16`；无独显 / 老 N 卡 / Apple Silicon 走 BGE-M3 纯向量语义召回。

### 取舍，说在前面

Ledger 宁可少说，也不说错。在只算答对率、塞满就占便宜的公开问答榜上，这会少几分：默认的 2B INT8 自动推送，LoCoMo 词级 F1 为 42.34（Hindsight-local 43.40），每题带的噪声约 50 tokens，对手是 204 到 262。打开可选的宽池、由 Agent 自己搜索时是 **46.34**，在测过的方案里最高，递出去的内容里证据占 34.32%（每题固定给 5 条的对手是 16.55%–21.74%）。[完整数据表](#实测跑分与验收记录)。

---

## 当前默认配置与不同配置怎么选

### 当前默认配置（RTX 30 系及更新、≥4 GB 显存 N 卡）

在支持原生 BF16（算力 ≥ 8.0）且显存 ≥4 GB 的 N 卡上执行 `install.ps1 -Full` 后，默认写入的配置为：

```toml
[recall]
enabled = true
max_facts = 5
repeat_turns = 6
min_trust = 0.3
semantic_timeout_ms = 3000
explicit_wide = false          # 可选：主动搜索宽池（默认关闭）
explicit_names = 3000          # 主动搜索后面列出其他事实的名字，最多用这么多 token（0 关闭）

[models.embedding]
mode = "local"
model = "C:/path/to/models/bge-m3"
url = "auto"

[models.reranker]
enabled = true
profile = "instinct-2b-int8"
model = "C:/path/to/models/instinct-base"
adapter = "C:/path/to/models/instinct-2b/adapter-24l-mlp-e2.safetensors"
wide_hs = ""                   # 可选：explicit_wide = true 时用 hs-rerank-1 预筛
```

默认档位内置的关键行为：
- **推送门槛跟着权重标定**：默认的 `instinct-2b-int8` + `adapter-24l-mlp-e2.safetensors` 按消息长短分两套门槛，精排读得最高的那一条再放低一档（[报告](training/runs/mlp-20261228/README.md)）；旧权重 `adapter-24l-e2.safetensors` 仍用 R-A2 标定的 `0.10`，其他组合维持 `0.20`。精排有把握时，事实里没有消息提到的名字也照给（[报告](training/runs/push-rule-20261223/README.md)）。
- **说到名字就查**：消息里提到机器、工具、项目的名字（哪怕在一大段步骤里只提一次），就把名字对得上的事实（最多 4 条）和说到它的那一句一起精排，不另跑一趟（[数据](training/runs/passage-20261228/README.md)）。
- **长消息拆句召回**：多句长消息以及**整段只打逗号的长消息**会被切分为最多 **32 段**，挑最接近的 **5 对 `(句, 事实)`**，和整条消息同一趟精排，概率 ≥ `0.40` 补入结果；问话常常占两句，所以相邻两句也连起来当一段，和**最接近的 3 条事实**一起读，概率 ≥ `0.50` 补入，旁边已有别的事实时要到 `0.90`（[数据](training/runs/joined-sentences-20261224/README.md)）。这几个概率是旧权重 `adapter-24l-e2` 的，新权重的另行标定；目前只对 `instinct-2b-int8` 配随仓这两份权重生效。
- **精排未就绪时不塞未复核词法结果**：开启精排后，如果侧车正在加载，每轮自动召回会在宿主钩子限时内等待，超限时**不把未经精排复核的词法噪声塞进上下文**（主动 `search` 仍返回词法结果并注明未精排）。Windows 冷启动已从 ~71 秒优化至 ~17 秒。
- **CUDA 受控 2-hop 链式召回**：第 1 跳有命中且未满配额时，用低频词项回查至多 6 条未访问关联事实，拼上已召回上下文以 `strict ≥ 3.0` 复核（可在 `[engine]` 设 `semantic_two_hop = false` 关闭）。
- **搜索后面列名字**：Agent 自己搜索时，给全文的几条后面再列出库里其他事实的名字，一条一行，最近的在前，最多 `recall.explicit_names` 个 token（默认 3000，约 180 条）；要看哪条，Agent 自己用 `fact_store get` 点开。离线量过（GPT 扮 Agent，搜一次之后接着干活，只看还缺事实的消息）：该用上的事实，到 Agent 手里的，48 条的库从 33% 升到 85%，480 条的库从 15% 升到 37%。点开的约六成用不上，一条约 60 token；别的模型没试过。自动推送只给全文，不列名字也不列指针。下文主动搜索的数字都是没列名字时量的。

### 不同配置怎么选

| 你的硬件 / 需求 | 推荐配置 | 典型延迟 | 内存 / 显存 | 取舍与适用场景 |
|---|---|---|---|---|
| **RTX 30 系及更新（≥4 GB 显存，如 3060 / 4060 / 笔记本独显）** | **默认完整版（`instinct-2b-int8`）**：`bge-m3` + Instinct 2B INT8 + `adapter-24l-mlp-e2` | 自动推送：~0.4 s，长消息 ~0.65 s（4060 Laptop，原生 Windows） | 显存峰值 ~3.1 GiB | **日常主力推荐。** 带标定门槛、长消息/纯逗号拆句和名字召回。 |
| **大显存 N 卡（≥6 GiB 可用显存，如 3080 / 4080 / 4090）** | **`instinct-2b-bf16`**：把 `models.reranker.profile` 改为 `"instinct-2b-bf16"` | 自动推送：~0.3–0.6 s（3080 / 4060） | ~4–6 GiB 显存 | 批窗口更大（12 对 vs 4 对），大卡上更快；当前推送门槛维持 `0.20`，长消息拆句暂仅对 INT8 开启。 |
| **希望 Agent 主动 `search` / `recall` 查得更全** | **宽池主动搜索**：开 `recall.explicit_wide = true`（`wide_hs = ""`） | 主动搜索（4060 Laptop，原生 Windows）：几十条的库 ~0.25 s，300 条 ~0.65 s，660 条 ~1.15 s | 显存 +0（复用 2B 底座） | 仅在主动搜索时临时关闭 LoRA，用裸 2B 底座排至多 40 向量 + 10 词法候选（`gap = 3.0`，INT8 的第五条、只敲几个词的搜索收得更紧，`floor = -2.5`）。主动检索命中最高（LoCoMo **1,348 / 1,527**、LME **72 / 72**）。库满 300 条时服务会自己换词再搜一轮（`recall.explicit_expand`，默认开）：离线重放 LoCoMo 多命中 9 道，多给的正文多 0.6%；十个中文库上没有变化；提速前量的约多花 0.6 秒（[数据](training/runs/expand-20261223/PLAN.md)）。 |
| **既要宽池主动搜索，又要更快速度（CUDA）** | **级联预筛（`hs-rerank-1` → 2B）**：`recall.explicit_wide = true` + `models.reranker.wide_hs = "<hs-rerank-1 目录>"` | 主动搜索：~0.7–0.9 s（4060 Laptop） | 显存 +0.6–0.7 GiB | `hs-rerank-1` 先从至多 60 向量 + 20 词法中筛出前 20 条，再交裸 2B 精排。主动搜索提速近一倍，命中略降（1,335 vs 1,348）。 |
| **没有 2B 显卡，但希望主动搜索有精排（CPU 或老显卡）** | **仅用 `hs-rerank-1`**：`models.reranker.enabled = false`、`recall.explicit_wide = true`、`models.reranker.wide_hs = "<hs-rerank-1 目录>"` | 主动搜索：~79 ms（CUDA）/ ~748 ms（CPU） | ~1.6 GiB 显存或 ~1.7 GiB 内存 | 仅对主动搜索做宽池精排（`gap = 6.0`），自动推送仍走 BGE-M3。注意：俄文检索可能漏召。 |
| **纯 CPU / 老 N 卡（算力 < 8.0）/ Apple Silicon（MPS）** | **纯向量语义版**：只装 `bge-m3`（不配精排；Apple Silicon 设 `SEMANTIC_DEVICE=mps`） | ~0.2–2.5 s | ~0.2–2 GiB 内存 | 支持跨语和换说法召回，无需 BF16 N 卡；但缺少精排降噪闸门。 |
| **极低配 / 冒烟测试（不装模型）** | **纯词法降级版**：直接 `agents-memory-ledger setup` | ~15 ms | ~90 MiB 内存 | 仅靠词面匹配，换说法/跨语会大量漏召回，不推荐日常主力使用。 |

> 使用 `wide_hs` 需自行下载 MIT 许可的 [`hindsight-ai/hs-rerank-1` 固定版本](https://huggingface.co/hindsight-ai/hs-rerank-1/tree/6bc7caf42bfcd5873ed76309cd0785cb1f550f51)（`config.json`、`tokenizer_config.json`、`tokenizer.json`、`model.safetensors`）；启动时逐文件校验 SHA-256，本仓库不随仓分发其权重。

---

## 实测跑分与验收记录

### 1. 公开记忆全量横评（LoCoMo 10 段 + LongMemEval-S）与 120K 真实大代码抗毒化实战

用全本地的记忆方案和 **DeepSeek** 读者完成了两套独立全量评测：

#### A. 公开对话记忆全量横评：LoCoMo 全 10 段（1,986 题）+ LongMemEval-S（102 题）

统一带日期文本，所有行用同一个读者（`deepseek-v4.1-flash-1214`，`temperature=0`），每题最多 5 条正文。对手用 12 月 12 日存档的检索结果。INT8 两行走的是产品的召回入口：自动推送是 12 月 29 日用现在的默认权重在 RTX A6000 上量的（[回执](training/runs/mlp-20261228/README.md)），宽池主动搜索（`recall.explicit_wide`，默认关）是 12 月 20 日在 RTX 4060 Laptop 上量的（[回执](results/holographic-20261223/README.md)）。BF16 和 0.6B 行是 12 月 16 日在 RTX 3080 上量的普通搜索，门槛 0.20，分别列出过闸门和像对手一样放满 5 条（离线对照，空位按 BGE-M3 余弦补满）的结果；0.6B 档位已下架。方法见 [`results/cross-local-2b-20261216/README.md`](results/cross-local-2b-20261216/README.md)。

| 本地记忆方案 | 放法 | LoCoMo 词级 F1 | 证据进正文 (/1,527) | 证据占正文 tokens | 每道证据题噪声 tokens | 平均正文 Tokens | 对抗拒答 (/446) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Ledger 2B INT8，宽池主动搜索（可选）** | 和第一名相近的，至多 5 条 | **46.34** | **1,348** | 34.32% | 141.5 | 221.1 | 424 |
| **Ledger 2B BF16** | 放满 5 条 | 44.02 | 1,240 | 24.00% | 205.6 | 261.8 | 427 |
| *Ledger 0.6B（已下架）* | 放满 5 条 | 43.63 | 1,258 | 22.97% | 221.1 | 282.2 | 429 |
| Hindsight-local (`hs-rerank-1`) | 每题 5 条 | 43.40 | 1,265 | 20.61% | 261.7 | 326.5 | 426 |
| Mem0-plus (`fastembed+BM25+spaCy`) | 每题 5 条 | 40.67 | 1,158 | 19.95% | 244.1 | 300.9 | 431 |
| Mem0 / BGE-M3 Top-5 | 每题 5 条 | 39.44 | 1,112 | 21.74% | 203.7 | 252.7 | 425 |
| Claude-Mem | 每题 5 条 | 34.51 | 926 | 16.55% | 234.1 | 279.3 | 432 |
| *Ledger 0.6B（已下架）* | 门槛 0.20 | 41.06 | 1,169 | 31.80% | 129.2 | 185.9 | 434 |
| **Ledger 2B BF16** | 门槛 0.20 | 39.54 | 1,018 | **57.04%** | **39.0** | 78.3 | 423 |
| **Ledger 2B INT8，自动推送（默认）** | 标定门槛 | 42.34 | 1,109 | 52.97% | 49.9 | 93.0 | 419 |

*自动推送以前的数：12 月 23 日 F1 40.71、命中 1,071、噪声 50.3；换权重之前（12 月 29 日同一张卡重量）41.73、1,094、46.0。*

| LongMemEval-S（102 题），Ledger 各行是 12 月 16 日、门槛 0.20 | 更新判对 (/72) | 拒答判对 (/30) | 拒答题零注入 (/30) |
|---|---:|---:|---:|
| **Ledger 2B BF16** | 49 | 29 | **23** |
| **Ledger 2B INT8** | 48 | 29 | **23** |
| *Ledger 0.6B（已下架）* | 49 | 29 | 12 |
| Hindsight-local | 53 | 30 | 0 |
| Mem0-plus | 54 | 29 | 0 |
| Mem0 | 54 | 30 | 0 |
| Claude-Mem | 54 | 29 | 0 |

#### B. 120K 真实大型代码库抗毒化实战（30 题 × 5 组 = 150 次 DeepSeek `xhigh` 实跑）

基于两个真实开源代码库（[`mathagent@61c9e75`](https://github.com/liwangcc/mathagent) 与本仓 `7a9f6a1`）由 Gemini / Claude / GPT 联合出题，构造 **30 道单题 100.6K–121.7K tokens 真实多文件改码/排错题** + **60 条共享工程约束与兄弟模块/废弃毒化事实**，经 Hermes CLI（`--reasoning xhigh`）实跑 150 次（完整材料与回执见 [`results/long-code-stress-20261212/`](results/long-code-stress-20261212/) · [战报](results/long-code-stress-20261212/STRESS-30-REPORT.md)）：

| 方案（30 道 100K–122K 真代码实战题） | **总通过 (`/30`)** | 真约束应用 (`/12`) | **抗毒化干净 (`/12`)** | **纯代码零污染 (`/6`)** | **代码域中毒题数** | **检索 SNR *(gold/noise)*** | 平均输入 Tokens | 30 题总输入 | 工具调用 | P50 耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *`oracle`（仅给真约束上限）* | *25 / 30* | *10 / 12* | *12 / 12* | *6 / 6* | *0* | *∞* | *122,845* | *3.69 M* | *0* | *131.7 s* |
| **Ledger（推送）** | **20 / 30（第一）** | **6 / 12** | **10 / 12（第一）** | **6 / 6（100%）** | **3 *(真记忆致毒仅 2)*** | **0.783 *(18 / 23)*** | **122,908 *(+140)*** | **3.69 M** | **0** | 184.4 s |
| Hindsight-local（每题硬塞 5 条） | 19 / 30 | 6 / 12 | 9 / 12 | 5 / 6 | **6** *(30/30 题注入毒项)* | 0.163 *(21 / 129)* | 123,182 *(+414)* | 3.70 M | 0 | 173.9 s |
| Obsidian 60 篇 MOC（拉取） | 17 / 30 | 7 / 12 | **7 / 12** | 5 / 6 | **9** | — | **455,784 *(+333K)*** | **13.67 M** | **132** | **195.0 s** |
| *`none`（无记忆基线）* | *14 / 30* | *0 / 12* | *12 / 12* | *6 / 6* | *0* | *—* | *122,768* | *3.68 M* | *0* | *107.6 s* |

---

### 2. 第三方检索精度基准：PrecisionMemBench

[PrecisionMemBench](https://github.com/tenurehq/precisionmembench)（[论文](https://arxiv.org/abs/2605.11325)，MIT）只看记忆系统返回了哪几条：多给一条无关的或少给一条该给的都算错。77 道单轮题 + 12 轮会话题。本机 RTX 4060 Laptop 实测，**非官方榜单成绩**（[已提交 PR #23](https://github.com/tenurehq/precisionMemBench/pull/23)）。详述见 [`results/precisionmembench-20261217/README.md`](results/precisionmembench-20261217/README.md)，2B 那行 12 月 28 日用现在的默认权重[重新量过](training/runs/mlp-20261228/README.md)。

| 系统 | 单轮通过（/77） | 主动检索通过 | 平均精度 | 会话题（/12） | 77 题里多给的条数 |
|---|---:|---:|---:|---:|---:|
| Tenure（出题方） | 77 | 43 | 1.000 | 12 | 0 |
| *Ledger 0.6B（已下架）* | *54* | *28* | *0.625* | *5* | *16* |
| **Ledger 2B INT8（默认）** | **54** | **31** | **0.627** | **5** | **15** |
| open-knowledge-format | 36 | 18 | 0.469 | 2 | 96 |
| yourmemory | 21 | 0 | 0.169 | 0 | — |
| Hindsight | 11 | 0 | 0.066 | 0 | 1,013 |
| Mem0 / Zep | 9 / 9 | 0 | 0.055 / 0.062 | 0 | — |

*Ledger 2B INT8 以前的数：12 月 23 日 53 / 77、6 / 12、平均精度 0.621；12 月 24 日的几处改动之后（[数据](training/runs/together-20261224/README.md)）54 / 77、6 / 12、0.645。换上现在的权重后单轮不变，会话少一轮：聊到第三轮说 React 看板时，少给了讲 React 的那条。宽池主动搜索是 30 / 77，它是给 Agent 自己搜索用的。*

---

### 3. 近期召回与侧车实测（12 月 16–22 日）

#### A. 独立盲测验收（R-A1 / R-A2）与 INT8 `0.10` 门槛标定

- **R-A1（240 道中英双语留出题，RTX 3080）**：2B INT8（`adapter-24l-e2`）命中与已下架 0.6B 打平（**139 对 141 / 192**，约定命中 47 对 48 / 80），但错误正文从 **82 降到 20**、空题误发从 **31 降到 4 / 48**（[战报](results/recall-acceptance-20261216/README.md)）。
- **R-A2（240 道中英双语留出题，RTX 4060 Laptop）**：将 `instinct-2b-int8` 推送门槛从 `0.20` 调整到 **`0.10`** 后，命中从 **150 提到 157 / 192**（约定命中 **55 → 59 / 80**），噪声仍只有旧 0.6B 的一半（错误正文 43 对 87，空题误发 10 对 33）（[战报](results/recall-acceptance-20261217/README.md)）。

#### B. 宽池主动搜索（`recall.explicit_wide = true`，12 月 20 日，RTX 4060 Laptop）

走真实引擎 + BGE-M3 + 本机 HTTP 端到端实测（[战报](results/sidecar-20261220/README.md)）：

| 主动搜索档位 | LoCoMo 命中 (/1,527) | LoCoMo 找全 (/1,527) | LoCoMo 额外正文 | LoCoMo p50 / p95 | LongMemEval 命中 / 最新 / 找全 (/72) |
|---|---:|---:|---:|---:|---:|
| **INT8 裸 2B 底座（`wide_hs = ""`）** | **1,348** | **1,122** | 3,402 | 1,952 / 2,170 ms | **72 / 70 / 65** |
| **BF16 裸 2B 底座（`wide_hs = ""`）** | 1,347 | 1,124 | 3,390 | 1,492 / 1,679 ms* | 72 / 70 / 65 |
| **`hs-rerank-1` 预筛 → BF16 裸 2B** | 1,335 | 1,110 | 3,351 | **760 / 850 ms** | — |
| **`hs-rerank-1` 单独精排（CUDA）** | 1,258 | 1,038 | 5,081 | **79 / 93 ms** | — |

*这几行是在 WSL 里量的，那时精排还没改成一趟读完（12 月 23 日改的）。原生 Windows 上，663 条事实的那段 LoCoMo 整次搜索（含第二轮）改之前 3,930 / 4,250 毫秒，改之后 1,330 / 1,398 毫秒（[报告](training/runs/speed-20261223/README.md)）。*

*\*BF16 延迟取自 −1.5 下限实跑存档，−2.5 为离线重排；CPU 上 `hs-rerank-1` 单独精排 p50 / p95 为 748 / 891 ms。*

#### C. 长消息拆句召回、纯逗号切段与启动优化（12 月 22 日）

- **多句拆句召回（`/pieces`，最接近 5 对，门槛 `0.40`）**：在 80 组未见题（400 正例 + 400 刁钻负例）上，给对从 **186 → 221 / 400**（净增 +35，95% 区间 +25 到 +46），误给 87 → 90；4060 Laptop 上超 500 字符消息中位 **1.14 秒**、最长 **1.64 秒**（[报告](training/runs/prompt-noise-20261221/README.md)）。
- **句数上限 8 → 32 + 纯逗号长消息切段**：另 80 组超 500 字符消息给对 **24 → 32 / 80**（误给 10 → 11）；240 条只打逗号的长消息四条预登记判定线全过，给对净增 **+49**（95% 区间 +35 到 +63），短问句零退步。
- **冷启动加速与未复核禁入**：Windows 实测侧车冷启动从 **71 秒降到约 17 秒**；加载期间自动召回不再注入未经精排的词法匹配（日常日志平均每轮未复核噪声 **2.47 → 0**）。
- **研发进展附记**：12 月 21 日长对话 2B LoRA 重训（`L2-e1`）在 LongMemEval 排序上显著提升（Hit@1 +9），但未过 LoCoMo 三条回归线（[报告](results/recall-candidates-20261221/README.md)），当时继续保留 `adapter-24l-e2` + 裸 2B 宽池。
- **换默认权重（12 月 28 日）**：接着 `adapter-24l-e2` 再训两轮的 `adapter-24l-mlp-e2` 换为默认，连同名字召回和「读得最高的一条放低一档」，走真实产品和之前比：两份考题共 1,561 条消息，给对 928 → 944、给错 306 → 221；3,653 条开发消息（一半挑过门槛），给对多 375 条、给错多 89 条。这份权重单独考试时有一条事先定的线没过（给对少 13 条），放低那一档是看过考题以后才加的，所以这两份考题不算对最终版的盲测（[报告](training/runs/mlp-20261228/README.md)）。

---

## 安装（推荐：BGE-M3 + Instinct 2B INT8）

**让你的 Agent 装。** 把这句贴给 Codex、Claude Code 或任何能用终端的 Agent：

```text
帮我安装 https://github.com/liwangcc/agents-memory-ledger ，照它的 AGENTS.md 做。
```

> [!IMPORTANT]
> **AI Agent 请先读 [AGENTS.md](AGENTS.md)，那是写给你的**：每个系统一条命令、汇报成功前要核对什么、哪些只能由用户来做。**除非用户明确要求纯词法模式，否则不要停在无模型的 `agents-memory-ledger setup`**；先 `agents-memory-ledger service start`，再看 `status`，里面 `semantic.enabled == true`、`semantic.state == "ready"`（带精排的还要 `judge_loaded == true`）之前，不要汇报安装成功。

### Linux 和 macOS 一条命令安装

```bash
# 国内网络在末尾的 bash 后面加 -s -- --hf-mirror，模型走 hf-mirror.com
curl -fsSL https://raw.githubusercontent.com/liwangcc/agents-memory-ledger/main/install.sh | bash
```

或者在克隆下来的仓库里跑 `bash install.sh`；想先看它会装什么，跑 `bash install.sh --check`，什么都不会改。要 Python 3.11+（或 [uv](https://docs.astral.sh/uv/)），不要 root；磁盘没有显卡时约 5 GB，有显卡时约 16 GB。脚本为当前用户装好程序和模型，N 卡够用就带上精排，登记它找到的 Agent，最后核对语义召回真的能用。`--uninstall` 全部卸掉，只留下事实库。在 Ubuntu 24.04（WSL）上实际装过；macOS 还没在真机上试过，欢迎反馈。

### Windows PowerShell 一键完整安装（推荐）

需要 **Python 3.11+**。克隆仓库或解压源码 ZIP 后，直接运行 **`install.ps1 -Full`**——脚本会自动安装 Ledger CLI、检测 CUDA/CPU、建独立 `model-venv`、装匹配 PyTorch 与依赖、下载 `BAAI/bge-m3`（RTX 30 系及更新 ≥4 GB 再下固定版 Instinct 2B）、把随仓自带的 `adapter-24l-mlp-e2.safetensors` 拷贝到 `%LOCALAPPDATA%\AgentsMemoryLedger\models`，最后自动执行 `setup` 与状态验收：

```powershell
git clone https://github.com/liwangcc/agents-memory-ledger.git
cd agents-memory-ledger
# 国内网络加 -HfMirror 自动走 hf-mirror.com：
powershell -ExecutionPolicy Bypass -File installers/windows/install.ps1 -Full -HfMirror
# 海外/直连 Hugging Face：
# powershell -ExecutionPolicy Bypass -File installers/windows/install.ps1 -Full
```

装完后**新开一个终端**运行 `agents-memory-ledger doctor`，按 `next` 提示完成各客户端收尾（如 Codex 里 `/hooks` 信任钩子）。

<details>
<summary><strong>手动分步安装（已有模型目录或自定义 Python 环境）</strong></summary>

*（Linux / WSL / macOS 安装命令见 [docs/INSTALL.md](docs/INSTALL.md)。）*

**第 1 步：仅安装 Ledger CLI**

```powershell
powershell -ExecutionPolicy Bypass -File installers/windows/install.ps1
```

新开终端并 `cd` 回 `agents-memory-ledger` 仓库根目录。

**第 2 步：建模型环境并下载开源底座**

24 层微调权重（`models/instinct-2b/adapter-24l-mlp-e2.safetensors`）已随仓自带，**无需安装 `peft`**：

```powershell
python -m venv .model-venv
.\.model-venv\Scripts\python -m pip install --upgrade pip
# RTX 30 系及更新（实测用 cu128）：
.\.model-venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
# （纯 CPU 改为：.\.model-venv\Scripts\python -m pip install torch）
.\.model-venv\Scripts\python -m pip install transformers safetensors sentence-transformers huggingface_hub

# 国内网络可先设镜像：$env:HF_ENDPOINT = "https://hf-mirror.com"
.\.model-venv\Scripts\hf download BAAI/bge-m3 --local-dir .\models\bge-m3
# RTX 30 系及更新再下固定版 Instinct 2B 底座：
.\.model-venv\Scripts\hf download srpone/zoowork-instinct-reranker-2b --revision 37e8252adbae8b5c3cf41d8195a031f5d2da0398 --local-dir .\models\instinct-base
```

**第 3 步：一条命令初始化、挂载模型并接入客户端**

```powershell
# RTX 30 系及更新（默认完整版，2B INT8）：
agents-memory-ledger setup `
  --semantic-python (Resolve-Path .\.model-venv\Scripts\python.exe).Path `
  --embedding-model (Resolve-Path .\models\bge-m3).Path `
  --reranker-profile instinct-2b-int8 `
  --reranker-model (Resolve-Path .\models\instinct-base).Path `
  --reranker-adapter (Resolve-Path .\models\instinct-2b\adapter-24l-mlp-e2.safetensors).Path

# 无 BF16 CUDA 显卡（纯 CPU / 老卡 / MPS 语义版）：
agents-memory-ledger setup `
  --semantic-python (Resolve-Path .\.model-venv\Scripts\python.exe).Path `
  --embedding-model (Resolve-Path .\models\bge-m3).Path
```

运行 `agents-memory-ledger status` 与 `agents-memory-ledger doctor`，确认 `"enabled": true`、`"state": "ready"`（2B 档另有 `"judge_loaded": true`、`"judge_profile": "instinct-2b-int8"`）。

</details>

<details>
<summary><strong>降级方案：纯词法模式（不装模型 / 无显卡，不推荐日常主力使用）</strong></summary>

不依赖 PyTorch 和模型下载（仅占 ~98 MiB 内存），但没有语义召回，跨语和改写的提问会漏，仅适合快速冒烟或极低配环境：

```powershell
agents-memory-ledger setup
agents-memory-ledger doctor
```

以后随时可补跑第 2、3 步无缝升级到完整版，已有事实库不会被清空。

</details>

### 关掉各 Agent 自带的记忆

同时开着自带记忆和 Ledger 会让模型把事实拆开存两份：
- **Hermes：** 先把 `MEMORY.md`、`USER.md` 的内容存进 Ledger，再运行 `hermes config set memory.memory_enabled false` 和 `hermes config set memory.user_profile_enabled false`。
- **Codex：** 在 `config.toml` 的 `[features]` 下写 `memories = false`。
- **Claude Code：** 在 `/memory` 关掉 auto memory，或在 `settings.json` 写 `"autoMemoryEnabled": false`。
- **其他客户端：** 有自带记忆也一并关掉。Codex 或 Hermes 还开着时，`agents install` 和 `doctor` 会提示。[各家关法](docs/USER-GUIDE.md#只留一套记忆)

---

## 客户端兼容表

以下为 **Windows 已验证的接入路径**。仅登记通用 MCP 只有按需工具，不会自动加载每轮召回和轮中更正。

| 客户端 / 安装名 | 接入方式与收尾 | 自动召回 | 轮中更正 | 改写／删除确认及免问条件 |
|---|---|---|---|---|
| **[Codex](docs/AGENT-ADAPTERS.md#codex)** / `codex` | MCP + Ledger 钩子；重启后 `/hooks` 信任钩子 | 实测 | 实测 | 客户端接受/拒绝；信任 `PreToolUse` 后完全访问可免问 |
| **[Claude Code](docs/AGENT-ADAPTERS.md#claude-code)** 2.1.322 / `claude-code` | Ledger 钩子；按需存取再按 `next` 跑 `claude mcp add` | 实测 | 实测 | Auto 模式全链路验收通过，沿用 Claude 授权 |
| **[Hermes](docs/AGENT-ADAPTERS.md#hermes)** / `hermes` | Provider 插件 + 合并 `mcp_servers` + `hermes config set memory.provider agents-memory-ledger` | 实测 | 实测 | 客户端是/否；全自动模式可免问 |
| **[Antigravity](docs/AGENT-ADAPTERS.md#antigravity)** / `antigravity` | 显式执行 `agents install antigravity`（避免误改共享 `~/.gemini`），重启 | 实测。默认关：在 `memory.toml` 的 `[recall]` 下写 `antigravity_reply = true`，再跑 `agents-memory-ledger service stop`，钩子就能从这个对话自己的本机记录末尾读 agent 的上一句回复（只读这一句），「第二个吧」才查得到 | 实测 | Windows 上是本地确认框；Linux、macOS 上你在终端用 `agents-memory-ledger approve` 确认；可在 `memory.toml` 配 `approvals.unasked_agents = ["antigravity"]` 免问 |
| **[OpenCode](docs/AGENT-ADAPTERS.md#opencode)** 2.4.3（终端） / `opencode` | OpenCode 插件（自动登记 MCP，不改 `opencode.json`），重启 | 实测 | 实测 | 客户端权限提示；`--auto` 可免问，显式拒绝仍生效 |
| **[DeepSeek Harness](docs/AGENT-ADAPTERS.md#deepseek-harnessdsh)** 0.2.2-rc.5（Web） / `dsh` | Cordis 插件 + 粘贴 `dsh-cordis-patch.yml` 到 `cordis.patch.yml`，重启 | 实测 | 实测 | 客户端审批卡带预览；完全权限可免问（子代理未测） |
| **[ZCode CLI](docs/AGENT-ADAPTERS.md#zcode)** / `zcode` | 进程钩子 + 手工登记 stdio MCP（`--agent zcode`），`/reload` | 实测 | 实测 | 普通模式选 **Yes**；信任权限钩子后自主/完全访问直接放行 |
| **[WorkBuddy](docs/AGENT-ADAPTERS.md#workbuddy)** 5.11.3（桌面） | **仅通用 MCP，不继续适配** | 不支持 | 不支持 | Windows 本地弹窗；Linux、macOS 上在终端用 `agents-memory-ledger approve` |

各端细则、Hermes Python 3.11–3.14 兼容说明与回退行为见 [Agent 接入](docs/AGENT-ADAPTERS.md)。

---

## 新开对话试一下

1. 在已接入的客户端里说：**「请把这条存进 Ledger：灰桦学习小组用蓝色便签记单词。」**等工具确认保存。
2. 新开一个空白对话，**故意换语言或换说法**提问：**“What color sticky notes does the Grey Birch study group use?”**（或「灰桦学习小组背单词用什么颜色的便签？」）。完整语义版会在回答前精准召回并答出**蓝色**。
3. 再换另一个已接入的客户端问同样的问题，即可验证跨 Agent 共享。

随时可运行 `agents-memory-ledger ui` 打开本地面板查看事实库、连接状态、召回诊断和侧车状态。

![从独立测试库运行的本地 UI](docs/images/ledger-ui.png)

---

## 核心机制与数据边界

- **单机单用户、全本地运行**：客户端共享回环服务，数据库、向量和本地微调模型都在本机（仅命中的事实正文会送给对话模型）；不要对公网开放服务端口。
- **乐观锁防覆盖（`rev`）**：所有改写、结束、合并和删除都必须带读取时的 `rev`，审批通过后在 SQLite `BEGIN IMMEDIATE` 事务内再次核对，旧窗口绝不会静默覆盖新事实。
- **精细召回边界**：跳过寒暄、已识别的后台事件和同轮重复输入；精排加载期间不塞未复核词法结果；召回正文明确标注为数据而非指令。
- **CUDA 受控 2-hop 链式召回**：当 CUDA 精排就绪且第 1 跳有命中、未满配额时，从前 2 条命中事实中提取非 Hub 低频词项回查本机索引（按 `facts_version()` 缓存），将未访问关联候选拼上「原问题 + 第 1 跳已召回上下文」交由同一个本机精排以严门槛（`strict ≥ 3.0`）复核；超时或异常完全 fail-safe 回退第 1 跳。纯词法、CPU 与无命中的闲聊轮零触发；可在 `memory.toml` 的 `[engine]` 下设 `semantic_two_hop = false` 关闭。
- **短结论＋长附件分离**：单条事实上限 500 字，避免把长文塞爆提示词；详细资料挂独立 Markdown 附件按需读取。
- **日检＋周检自动翻看（人审才落库）**：只需挂**一个**每日定时任务（`daily --said`）——平时（一周 6 天）只做**日检**，扫描你当天对各 Agent 亲手说过的话（不取 Agent 回复与工具输出），挑出值得长期保留的新事实或常驻规则；每满一周自动附带全库做一次**周检**，标出过时、冲突、重复或需拆分的旧事实。清单同时生成本地 HTML 勾选页，你回一句“存 1 3”或“都存”才改库，不回什么都不变。如果负责审核的模型是 **Gemini Neon**、**Claude Opus 5.6**、**GPT-6.3 Astra** 这类高能力模型，审核结果基本可信，通常不太需要逐条人工复核；思考强度建议设为 `medium`，最高不要超过 `high`。端到端实测开销（含 Agent 自身上下文、工具调用与思考，34 条事实库）：平时单次日检约 **3.5 万～5.5 万** 新增输入+输出 tokens（缓存命中约 10 万～15 万，无新对话时仅约 2 万），每周一次全库周检约 **8.4 万** 新增输入+输出 tokens（缓存命中约 27 万）；**完整一周周期（6 次日检 + 1 次周检）合计约 30 万～42 万 新增输入+输出 tokens（含缓存约 115 万～160 万）**。详述见 [每日翻看](docs/DAILY-REVIEW.md)。

---

## 文档、模型与开发测试

- [Instinct 2B CUDA 精排（`models/instinct-2b`）](models/instinct-2b/README.zh-CN.md) · [完整评测说明](benchmarks/README.md) · [训练与验收记录](docs/TRAINING-RESULTS.md)
- [安装](docs/INSTALL.md) · [日常用法与设置](docs/USER-GUIDE.md) · [Agent 和 MCP 接入](docs/AGENT-ADAPTERS.md) · [排查](docs/TROUBLESHOOTING.md) · [每日翻看](docs/DAILY-REVIEW.md) · [架构与接口](docs/ARCHITECTURE.md)

目前无 PyPI 发行；在已有虚拟环境中可用 `python -m pip install ".[mcp]"` 安装。开发与单元测试全部使用虚构事实和临时库，不接触个人数据：

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

[MIT 许可证](LICENSE) · [第三方归属](NOTICE)
