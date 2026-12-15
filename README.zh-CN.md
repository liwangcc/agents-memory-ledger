# Agents’ Memory Ledger

[English](README.md) | **简体中文**

**可量化、低噪声、多 Agent 共享的本机长期记忆服务。**

区别于把整本 `MEMORY.md` 或 Obsidian Markdown 文件夹硬塞进每轮上下文的做法，Ledger 把精炼、带版本号的事实保存在本机 SQLite 账本里；每轮对话前，由轻量的本地侧车（**BGE-M3** + 共用同一个 **Qwen3-Reranker-0.6B** 底座的两个 9 MB 微调 LoRA，分别负责**召回精排**与**保存提醒**）按需精准注入相关记忆，闲聊时保持安静。

[一键完整安装（`-Full`）](#安装推荐完整语义＋双-lora-版) · [公开横评与 120K 真代码实战](#实测对比与资源占用) · [客户端兼容表（7 家 Agent）](#客户端兼容表) · [下载源码 ZIP](https://github.com/liwangcc/agents-memory-ledger/archive/refs/heads/main.zip)

![Agents' Memory Ledger 公开题集（LoCoMo 10 段、LongMemEval-S）与 120K 真实代码抗毒化横评](docs/images/public-benchmarks-comparison.zh-CN.svg)

---

## 为什么用 Ledger？

| 痛点 | Ledger 怎么解决 |
|---|---|
| **同一个 Agent，常开新对话** | 比如告诉 Claude Code「这个项目的回归测试要用独立数据库」。下次开新对话哪怕换种问法或换语言聊测试，它能在回答前找回这条规则；规则变了就原地修订同一条事实并留历史，不会越堆越乱。 |
| **在多个 Agent 之间切换** | **Codex、Claude Code、Hermes、Antigravity、OpenCode、DeepSeek Harness、ZCode** 共用同一个本机服务与事实库。在 Hermes 里改了截止日期，Codex 下次工具返回时自动收到更正，拿旧版本回写会被乐观锁（`rev`）拦截。 |
| **Markdown 目录 / 裸 RAG 噪声大、没指标** | 检索、精排、保存提醒都有公开合成集和留出集量化评测；不靠玄学提示词，平时静默、该出时精准命中。 |
| **全本机运行、资源克制** | 整套完整版（BGE-M3 + 底座 + 双 LoRA）实测仅占 **~264 MiB 系统内存**（主服务 + 侧车）与 **~2.4–2.5 GiB 专用显存**，RTX 3060、普通游戏本甚至 4 GB 显卡/核显都能轻松跑；无独显也可跑纯 CPU 语义版。 |

---

## 实测对比与资源占用

### 1. 公开记忆全量横评（LoCoMo 10 段 + LongMemEval-S）与 120K 真实大代码抗毒化实战

为了检验离线本地记忆在**公开标准题集**与**真实大型代码库重压**下的真实表现，我们在同一台 RTX 4060 Laptop（8 GB 显存）和同一 **DeepSeek** 读者下完成了两套独立全量评测：

#### A. 公开对话记忆全量横评：LoCoMo 全 10 段（1,986 题）+ LongMemEval-S（102 题）

统一带日期文本、同一 DeepSeek 读者（`temperature=0`）、每题最多 5 条正文，对比 5 套全本地记忆方案（完整方法、逐题 CSV 与 12,666 份去重回执见 [`results/full-local/README.md`](results/full-local/README.md) · [`metrics.md`](results/full-local/metrics.md)）：

| 本地记忆方案（LoCoMo 全 10 段 / 1,986 题） | 命中 (/1,527) | 找齐 (/1,527) | **证据精确率** | 上游可答题 F1 | 词级 F1 | 对抗拒答 (/446) | 平均正文 Tokens | LongMemEval-S 更新判对 (/72) / 拒答静默 (/30) / 正文 Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Ledger 完整双 LoRA** | 1,168 | 960 | **28.54%（第一，新增 9 段 9/9 全胜）** | **38.97** *(94.5% 最优)* | 41.15 | 422 | **186.0（-43%）** | 53/72 · **12/30 零注入静默** · **228.6 tok** |
| Hindsight-local (`hs-rerank-1`) | **1,265** | **1,050** | 19.29% | **41.24** | **44.81** | 420 | 326.5 | **58/72** · 0/30 *(30/30 塞满 5 条)* · 399.3 tok |
| Mem0-plus (`fastembed+BM25+spaCy`) | 1,158 | 948 | 17.17% | 37.09 | 41.17 | **426** | 300.9 | **58/72** · 0/30 *(30/30 塞满 5 条)* · 404.9 tok |
| Mem0 / 裸 BGE-M3 Top-5 | 1,112 | 902 | 16.23% | 35.44 | 39.16 | 420 | 252.7 | 56/72 · 0/30 *(30/30 塞满 5 条)* · 401.0 tok |
| Claude-Mem 本地 | 926 | 768 | 12.97% | 31.75 | 34.99 | 425 | 279.3 | 56/72 · 0/30 *(30/30 塞满 5 条)* · 374.8 tok |

- **以 57% 的上下文 Token 拿回 ~94.5% 最优答题水平**：在新增 9 段未见过的长对话中，Ledger 每一段的证据精确率均排第一（`28.54%` vs `12.97%–19.29%`），上游 F1 正面领先 `Mem0-plus`（+1.88）、`Mem0`（+3.53）、`Claude-Mem`（+7.22）；短板集中在时间定位、多跳找齐与未配对旧状态覆盖（见 [`results/full-local/README.md`](results/full-local/README.md) 诚实复盘）。

#### B. 120K 真实大型代码库抗毒化实战（30 题 × 5 组 = 150 次 DeepSeek `xhigh` 实跑）

干净单轮闲聊题很难惩罚「每轮硬塞 5 条垃圾记忆」的做法。为此，我们基于两个真实开源代码库（[`mathagent@61c9e75`](https://github.com/liwangcc/mathagent) 与本仓 `7a9f6a1`）由 Gemini / Claude / GPT 三方联合出题，构造了 **30 道单题 100.6K–121.7K tokens（双分词器核验）真实多文件代码改码/排错题** + **60 条共享工程约束与兄弟模块/废弃毒化事实**（12 应用 / 12 抗毒化 / 6 纯代码排错），全套经 Hermes CLI（`--reasoning xhigh`）实跑 150 次（完整试题、材料包、验包与复现脚本、150 份逐题原始回执见 [`results/long-code-stress-20261212/`](results/long-code-stress-20261212/) · [战报](results/long-code-stress-20261212/STRESS-30-REPORT.md) · [打包下载 ZIP](results/long-code-stress-20261212/long-code-stress-20261212.zip)）：

| 方案（30 道 100K–122K 真代码实战题） | **总通过 (`/30`)** | 真约束应用 (`/12`) | **抗毒化干净 (`/12`)** | **纯代码零污染 (`/6`)** | **代码域中毒题数** | **检索 SNR *(gold/noise)*** | 平均输入 Tokens | 30 题总输入 | 工具调用 | P50 耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *`oracle`（仅给真约束上限）* | *25 / 30* | *10 / 12* | *12 / 12* | *6 / 6* | *0* | *∞* | *122,845* | *3.69 M* | *0* | *131.7 s* |
| **Ledger 双 LoRA（推送）** | **20 / 30（第一）** | **6 / 12** | **10 / 12（第一）** | **6 / 6（100%）** | **3 *(真记忆致毒仅 2)*** | **0.783 *(18 / 23)*** | **122,908 *(+140)*** | **3.69 M** | **0** | 184.4 s |
| Hindsight-local（每题硬塞 5 条） | 19 / 30 | 6 / 12 | 9 / 12 | 5 / 6 | **6** *(30/30 题注入毒项)* | 0.163 *(21 / 129)* | 123,182 *(+414)* | 3.70 M | 0 | 173.9 s |
| Obsidian 60 篇 MOC（拉取） | 17 / 30 | 7 / 12 | **7 / 12** | 5 / 6 | **9** | — | **455,784 *(+333K)*** | **13.67 M** | **132** | **195.0 s** |
| *`none`（无记忆基线）* | *14 / 30* | *0 / 12* | *12 / 12* | *6 / 6* | *0* | *—* | *122,768* | *3.68 M* | *0* | *107.6 s* |

- **高信噪比在 120K 真实代码下正面反杀硬塞 5 条**：Hindsight-local 在检索层虽然多找齐 3 题（`13/13` vs `10/13`），但 30/30 题全带毒、注入 129 条噪声（SNR `0.163` vs Ledger `0.783`，差 **4.8 倍**），导致 DeepSeek 在 4 道应用题（`g_t01`、`g_t02`、`g_t03`、`o_t02`）与多道抗毒/纯码题上直接把错误规则写进代码，最终端到端反被 Ledger（`20/30`）反超；
- **Obsidian 60 篇 MOC 在 120K 代码下代价暴涨**：不仅总分垫底（`17/30`）、代码毒化达 **9 题**，每次翻笔记重发 120K 代码上下文累计触发 **132 次工具调用**、30 题总输入冲到 **13.67M tokens（比 Ledger 多烧整整 1,000 万 tokens，净增记忆开销是 Ledger 的 2,378 倍）**。

---

### 2. 100 题外部三方同题对比：Ledger vs 上游 Holographic vs Obsidian（Hermes CLI）

![Agents' Memory Ledger vs 上游 Holographic v0.30.1 vs Obsidian MOC 实测对比](docs/images/benchmark-comparison.zh-CN.svg)

在**完全相同**的 100% 虚构 30 事实 / 100 题双语与干扰题集上实测（[`benchmarks/synthetic-semantic.json`](benchmarks/synthetic-semantic.json)：30 条虚构工程规范、60 道正例含具名提问与无词面重合的跨语改写提问、40 道负例含共享技术词的通用 CS 干扰题；Windows + RTX 4060 Laptop GPU）：

- **上游 Holographic `v0.30.1`**（[`benchmarks/run_holographic.py`](benchmarks/run_holographic.py)）：未修改的上游原版引擎（`76689f95`），分别测**开启原生 `embeddings: on`＋z-score 向量离群门（`z_bar(N, margin=1.0)`，使用完全相同的本地 `bge-m3`）**以及纯词法基线。
- **Obsidian 知识库 + 常驻 MOC 图谱**（[`benchmarks/run_obsidian.py`](benchmarks/run_obsidian.py)）：按 X（Karpathy LLM Wiki）、YouTube（MOC + `CLAUDE.md`）、抖音/B站主流教程搭建——两个分类 Markdown 目录（`notes/engineering/`、`notes/operations/`，共 30 篇带 YAML frontmatter 和 `[[双链]]` 的笔记）+ 常驻目录图谱 `index.md`（每轮固定 ~826 tokens），由 **Hermes CLI**（`deepseek-v4.1-flash-1017`，`--reasoning none`，`--ignore-rules -t file` 完全隔离运行）按需调用文件工具查阅。

| 方案（同一批 30 事实 / 100 题） | 召回率 Hit@5 (/60) | 条目精确率 / SNR | Token 有效信号比 *(目标正文 / 记忆总开销)* | 负例误召回 (/40) | 检索延迟 (P50 / P95) | 记忆相关 Token 开销 / 题 | 额外工具调用 | 本地内存 / 显存 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ledger 完整双 LoRA 栈（`bge-m3` + 底座 + `recall-lora` + `keep-lora`）** | **60 / 60 (100.0%)** | **88.2% (7.50 : 1)** | **50.0%** *(1,444 / 2,888)* | **8 / 40** *(32/40 注入 0 tok)* | **140.8 / 165.8 ms** | **~29 tokens** | **0** | 264 MiB / 2.37 GiB |
| Ledger（仅 `bge-m3` 向量） | 57 / 60 (95.0%) | 72.2% (2.59 : 1) | 41.4% | 18 / 40 | 52.4 / 71.8 ms | ~33 tokens | **0** | 205 MiB / 1.21 GiB |
| Ledger（纯词法降级） | 42 / 60 (70.0%) | 68.9% (2.21 : 1) | 39.6% | 15 / 40 | 24.6 / 29.9 ms | ~26 tokens | **0** | 98 MiB / 0 |
| 上游 Holographic `v0.30.1` + **`bge-m3` 向量离群门** *（同关键词）* | 49 / 60 (81.7%) | 70.0% (2.33 : 1) | 40.1% | 17 / 40 | 29.6 / 50.0 ms *（进程内＋本地 HTTP）* | ~29 tokens | **0** | ~1.2 GiB 显存 |
| 上游 Holographic `v0.30.1` + **`bge-m3` 向量离群门** *（无关键词）* | 49 / 60 (81.7%) | 72.1% (2.58 : 1) | 41.3% | 15 / 40 | 30.3 / 54.0 ms *（进程内＋本地 HTTP）* | ~29 tokens | **0** | ~1.2 GiB 显存 |
| 上游 Holographic `v0.30.1` *（纯词法，同关键词）* | 42 / 60 (70.0%) | 68.9% (2.21 : 1) | 39.6% | 15 / 40 | 3.7 / 5.8 ms *（进程内）* | ~26 tokens | **0** | 进程内 |
| Obsidian 目录＋常驻 MOC *（Hermes CLI，`deepseek-v4.1-flash-1017`）* | 59 / 60 (98.3%) | 98.3% *（仅计读文件；**另常驻注入 2,940 条无关目录项**）* | **0.34%** *（仅计常驻 MOC 也仅 1.7%）* | 1 / 40 读文件 *（**40/40** 全吃 826-tok 目录）* | **6,726 / 8,207 ms** *（读笔记时；全 100 题中位 5,759 ms）* | **+4,192 净增输入 tokens** *（826 常驻 MOC + 二次往返）* | **63 次** | 0 *（走云端模型）* |

**三方实测揭示的真实差距：**
- **对比上游 Holographic `v0.30.1`（即使开启同款 `bge-m3`＋原生向量离群门）**：开启离群门确实把上游召回从 `42/60`（70.0%）拉到 **`49/60`（81.7%）**，但跨语改写仍漏 11 题，且词法干扰误报未被精排拦住（非目标 21 条、负例误召回 `17/40`、SNR `2.33 : 1`）。用**同一个 `bge-m3` 模型**，Ledger 完整双 LoRA 栈把召回进一步提到 **60 / 60（100.0%，+18.3 个百分点）**、SNR 提升 **3.2 倍（`2.33 : 1 → 7.50 : 1`）**、非目标噪声再砍 **62%（`21 → 8`）** 且 60 道正例零误挂，代价仅是 141 ms 本地耗时与 2.37 GiB 显存（大批量压力峰值 **2.51 GiB**，见 [`results/round-v4.md`](results/round-v4.md)）。
- **对比 Obsidian 目录＋常驻图谱（MOC）**：在只有 30 篇笔记的小库上，大模型直接扫整张 MOC 确实能拿到很高的读文件命中率（`59/60`），但**常驻目录本身就是每轮都在注入的固定噪声**，加上教程不提的延迟与 Token 账单：
  - **常驻目录即噪声（Token 有效信号比仅 0.34%）**：100 题（包括全部 40 道闲聊/通用题）每轮都被硬塞全部 30 条目录项（**826 × 100 = 82,600 tokens**，累计 **2,940 条无关目录噪声**）；即使只算常驻 MOC 不算工具往返，有效目标正文占比也只有 **1.7%**；计入全部净增输入（419,228 tokens）后有效信号比仅 **0.34%**，而 Ledger 是 **50.0%**（**信噪密度高 ~147 倍**，且 32/40 负例注入为 0 tokens）；
  - **检索慢 48 倍**：模型每次翻笔记要多走一轮工具往返，拿齐记忆的中位耗时 **6.73 秒（P95 8.21 秒）**，而 Ledger 只要 **0.14 秒**；
  - **记忆 Token 消耗高 ~145 倍**：扣除 Hermes 空跑基线（4,458 输入 tokens）后，Obsidian 方案平均每题净增 **+4,192 输入 tokens**（100 题净增 **419,228 tokens**、总消耗 **881,896 tokens**），而 Ledger 100 题累计注入仅 **2,888 tokens（~29 tokens/题）**。即便在单轮固定前缀下 API 缓存能分摊一部分输入计费（本次测得 `cache_read = 834,944`），在真实多轮长对话里，每次多出一轮 `read_file` 往返仍会重复发送整段对话历史并叠加秒级等待；
  - **规模一大线性膨胀**：涨到 300–1,000 篇时，常驻图谱本身就会膨胀到 **8,000–27,000 tokens/轮**，且没有跨 Agent 乐观锁（`rev`）、轮中更正广播与保存提醒门控；
  - **拉取式（Pull）的测试上限偏差**：Obsidian 完全依赖模型**主动想起来去查**；在干净的单问测试里（无长代码/日志干扰、仅文件工具），`59/60` 测出的是它的**最好情况上限**——真实复杂开发任务上下文越长，模型越容易顾着改代码而直接忽略知识库；而 Ledger 与 Holographic 走的是对话前**确定性推送（Push）**，不依赖模型自觉。
- 可复算原始回执：[Ledger 完整版](benchmarks/results/windows-semantic-bench-full.json) · [Ledger BGE-M3](benchmarks/results/windows-semantic-bench-embedding.json) · [Ledger 纯词法](benchmarks/results/windows-semantic-bench-lexical.json) · [Holographic 向量离群门（同词）](benchmarks/results/windows-semantic-bench-holographic-emb-kw.json) · [Holographic 向量离群门（无词）](benchmarks/results/windows-semantic-bench-holographic-emb-nokw.json) · [Holographic 纯词法](benchmarks/results/windows-semantic-bench-holographic-kw.json) · [Obsidian + Hermes CLI](benchmarks/results/windows-semantic-bench-obsidian-hermes.json)。

### 3. 端到端真实任务实测（60 条记忆里埋 10 道拿不到必做错的工程任务）

为了测真实干活而不是纯问答，我们在 **60 条虚构记忆**里埋入 10 条完全无法靠常识猜出的独特项目事实（测试端口 `55432`、背景色 `#1E1D1B`、备份桶 `archive-ro`、测试发信 `Mailpit:1025`、事故频道 `#inc-bridge`、死信队列 `dlq-urgent`、`UPDATE_GOLDEN=1`、周五 `16:00` 冻结、`Okabe-Ito` 调色板、`20` 分钟硬件密钥超时），让**同一个 Hermes CLI（`deepseek-v4.1-flash-1017`，`--reasoning none`）**带着三套配置完成 10 道真实配置/代码任务（[`benchmarks/real-tasks.json`](benchmarks/real-tasks.json)）：

| 对照组（60 条背景记忆 / 10 道真实工程任务） | 任务通过率 | 记忆检索耗时 P50 | 整轮端到端耗时 P50 | 10 题总耗时 | 10 题总 Token | 平均 Token / 题 |
|---|---:|---:|---:|---:|---:|---:|
| 无记忆基线 | 1 / 10 (10%) | — | 5.51 s | 108.9 s | 44,673 | 4,467 |
| **Ledger 完整双 LoRA（推送式）** | **10 / 10 (100%)** | **0.20 s** *(199 ms)* | **5.56 s** | **70.2 s** | **48,557** *(仅比无记忆多 8.7%)* | **4,856** |
| Obsidian 60 篇目录＋MOC（拉取式） | 10 / 10 (100%) | **6.28 s** *(慢 31.5 倍)* | **8.62 s** *(慢 55%)* | 89.5 s | **124,760** *(多烧 2.57 倍)* | **12,476** |

- 无记忆时模型做错 **9 / 10**（只能猜错或反问用户，仅蒙对 1 题 `Mailpit:1025`）；
- **Ledger（推送式）** **10 / 10 全过**，整轮 P50 耗时 **5.56 秒**（几乎与无记忆的 5.51 秒持平），10 题总消耗仅 **48,557 tokens**（比无记忆只多 8.7%）；
- **Obsidian 60 篇 MOC（拉取式）** 虽然也能拿到 10/10，但**仅 10 道任务就多烧了 +76,203 tokens（2.57 倍）**（60 篇常驻 MOC 每轮占 1,466 tokens + 11 次工具往返），记忆查找慢 **31.5 倍**（6.28 秒 vs 0.20 秒），整轮耗时慢 **55%**。原始回执：[`benchmarks/results/windows-real-tasks-comparison.json`](benchmarks/results/windows-real-tasks-comparison.json) · 运行脚本：[`benchmarks/run_real_tasks.py`](benchmarks/run_real_tasks.py)。

### 4. 随仓自带的提醒微调权重（`keep-lora`）留出集实测

[`models/keep-lora`](models/keep-lora/README.zh-CN.md) 与召回精排共用同一个 `Qwen3-Reranker-0.6B` 底座（底座只加载一次，CUDA 上单句约 50 ms），自动判断用户这句话是否值得长期保存并提醒模型：

| 留出验收集（各 100 句，50 句该存 + 50 句普通） | 方案 | 提醒命中（/50） | 误提醒（/50） |
|---|---|---:|---:|
| **K-A5**（未参与调参的干净验收集） | 内置对照库＋词表 | 29 / 50 | 14 / 50 |
| **K-A5**（未参与调参的干净验收集） | **自带 `keep-lora`（0.6B，本地 CUDA）** | **50 / 50** | **3 / 50** |
| **K-A6**（每句都含「以后/remember」等触发词） | 纯词表规则 | 50 / 50 | 50 / 50 |
| **K-A6**（每句都含触发词） | **自带 `keep-lora`（0.6B，本地 CUDA）** | **49 / 50** | **2 / 50** |

完整训练与历次验收记录见 [`docs/TRAINING-RESULTS.md`](docs/TRAINING-RESULTS.md)。

### 5. 大规模留出集与 618 题同题对照（`recall-lora`）

- **360 行留出集 `J-H`（165 可答题 + 195 负例）：** 采用现行 `KEEP=0.20` 门槛后，命中保持 **147 / 165（89.1%）** 且 **0 目标丢失**（退出全文的 4 条全部保留在指针行），同时把可答题错误全文压降 **72%（`97 → 27`）**、噪声行压降 **62%（`81 → 31`）**（[`benchmarks/results/keep-threshold-J-H.json`](benchmarks/results/keep-threshold-J-H.json)）。
- **CUDA 受控 2-hop 关联召回（`TWO_HOP_STRICT=3.0`，零重训复用 `recall-lora`）：** 在上述 100 题双语基准（`60/60`，非目标 `8`，SNR `7.50`）与 258 题多语密集库 `J-dev`（199 事实库，非目标 `16`，负例 `11/123`，SNR `4.96`）上均实现 **0 噪声回退**（裸二跳在 `J-dev` 产生的 167 条噪声全部被拦截）；在 46 事实 / 44 题合成 2-hop 链式基准（含共享同桥接实体的强干扰项）上，跨事实双跳全拿齐率从 **8 / 18（44.4%）** 提升至 **16 / 18（88.9%）**，同实体干扰误召回 **0 / 18**、负例新增 **0**。
- **618 行前身同题对照（300 道有标准答案）：** 对比当时 Holographic v0.31.4（带同一套关键词，只计全文展示）：

| 前身实验臂 | 命中@5 | 展示全文 | 其中非目标 | 噪声行 | 混淆行 |
|---|---:|---:|---:|---:|---:|
| Holographic 原版，不带关键词 | 206 / 300（68.7%） | 1,139 | 915 | 142 | 45 |
| Holographic 原版，带关键词（公平基线） | 244 / 300（81.3%） | 1,273 | 1,004 | 155 | 52 |
| 前身日常版，原版 Qwen3-Reranker-0.6B 复核 | 273 / 300（91.0%） | 822 | 524 | 129 | 31 |
| 前身日常版，`recall-lora` + 重拟合系数 | **276 / 300（92.0%）** | **673** | **365（-63.6%）** | **122** | **31** |

`recall-lora` 在 27 个自写合成库（23,328 对）上训练、3 个留出库（2,592 对）上评测，留出 AUC **0.9919 → 0.9976**；不重拟合系数、仅换权重为 **272/300**、非目标 **263**。此表为前身检索实验，不能直接等同于模型最终回答正确率。[完整评测说明与复算入口](benchmarks/README.md) · [原始回执](https://github.com/liwangcc/hermes-optimization/blob/9305d5112f2b461d1a4704db269a670638a56924/memory/recall-race/finetune/receipts/subset-618.txt)。

---

## 安装（推荐：完整语义＋双 LoRA 版）

> [!IMPORTANT]
> **给自动帮用户安装的 AI Agent（Claude Code / Codex / Antigravity / Hermes / Cursor 等）的硬要求：**
> **除非用户明确要求纯词法模式，否则不要停在无模型的 `agents-memory-ledger setup`！**
> 1. 先检查硬件（`nvidia-smi` 看是否有 ≥4 GB 显存的 NVIDIA 显卡；完整版仅需 ~2.4–2.6 GiB 显存）。
> 2. **有 CUDA 显卡**：必须按下面步骤安装完整版（`bge-m3` + 固定版 `Qwen3-Reranker-0.6B` 底座 + 仓库自带的 `models/recall-lora/adapter.safetensors` + `models/keep-lora`）。
> 3. **无 CUDA（纯 CPU / Apple Silicon）**：至少安装 `bge-m3` 语义检索（不传 `--reranker-model`；Apple Silicon 可设环境变量 `SEMANTIC_DEVICE=mps`）。
> 4. **汇报“安装成功”前的必做验收**：运行 `agents-memory-ledger status` 和 `agents-memory-ledger doctor`：
>    - CUDA 完整版必须确认：`semantic.enabled == true`、`semantic.state == "ready"`、`semantic.judge_loaded == true`、`semantic.reminder_loaded == true`。
>    - 无 CUDA 语义版必须确认：`semantic.enabled == true`、`semantic.state == "ready"`。
>    - 若 `semantic.enabled == false`，**禁止**向用户汇报完整安装成功，须明确说明当前仅为**纯词法降级模式**以及缺少哪一步。

### 硬件选型一览

| 你的设备 | 推荐档位 | 典型召回耗时 | 内存 / 显存 |
|---|---|---|---|
| **NVIDIA 显卡（≥4 GB 显存，如 3060 / 4060 / 笔记本独显）** | **完整双 LoRA 版**：`bge-m3` + `Qwen3-Reranker-0.6B` + `recall-lora` + `keep-lora` | ~140–300 ms | ~264 MiB 内存 + ~2.4–2.5 GiB 显存 |
| **纯 CPU / 核显（无 CUDA）** | **语义向量版**：仅装 `bge-m3`（CPU 上不要开精排） | ~0.4–2.5 s（`setup` 自动测速校准） | ~200 MiB–2 GiB 内存 |
| **Apple Silicon（MPS）** | `bge-m3`（设 `SEMANTIC_DEVICE=mps`；macOS 全链路待补验收） | ~0.2–0.3 s（前身 M 系列回执） | 统一内存 |
| **无模型降级版** | 纯词法（换说法/跨语会大量漏召回） | ~15 ms | ~90 MiB 内存 |

### Windows PowerShell 一键完整安装（推荐）

需要 **Python 3.11+**。克隆仓库或解压源码 ZIP 后，直接运行 **`install.ps1 -Full`**——脚本会自动安装 Ledger CLI、检测 CUDA/CPU、建独立 `model-venv`、装匹配 PyTorch 与依赖、下载 `BAAI/bge-m3`（CUDA 机器同时下固定版本 `Qwen3-Reranker-0.6B`）、把随仓自带的两份 LoRA 拷贝到 `%LOCALAPPDATA%\AgentsMemoryLedger\models`（删源码目录也不影响运行），最后自动执行 `setup` 与状态验收：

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
<summary><strong>手动分步安装（已有模型目录、自定义 Python 环境，或 Linux/WSL/macOS）</strong></summary>

*（Linux / WSL / macOS 安装命令见 [docs/INSTALL.md](docs/INSTALL.md)。）*

**第 1 步：仅安装 Ledger CLI**

```powershell
powershell -ExecutionPolicy Bypass -File installers/windows/install.ps1
```

新开终端并 `cd` 回 `agents-memory-ledger` 仓库根目录。

**第 2 步：建模型环境并下载开源底座**

两份微调权重（`models/recall-lora/adapter.safetensors` 和 `models/keep-lora/`，各约 9 MB）已随仓自带，**无需安装 `peft`**：

```powershell
python -m venv .model-venv
.\.model-venv\Scripts\python -m pip install --upgrade pip
# 有 NVIDIA 显卡（CUDA 12.x）：
.\.model-venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
# （纯 CPU 改为：.\.model-venv\Scripts\python -m pip install torch）
.\.model-venv\Scripts\python -m pip install transformers safetensors sentence-transformers huggingface_hub

# 国内网络可先设镜像：$env:HF_ENDPOINT = "https://hf-mirror.com"
.\.model-venv\Scripts\hf download BAAI/bge-m3 --local-dir .\models\bge-m3
.\.model-venv\Scripts\hf download Qwen/Qwen3-Reranker-0.6B --revision e61197ed45024b0ed8a2d74b80b4d909f1255473 --local-dir .\models\qwen3-base
```

**第 3 步：一条命令初始化、挂载双 LoRA 并接入客户端**

```powershell
# 有 NVIDIA CUDA 显卡（推荐完整版）：
agents-memory-ledger setup `
  --semantic-python (Resolve-Path .\.model-venv\Scripts\python.exe).Path `
  --embedding-model (Resolve-Path .\models\bge-m3).Path `
  --reranker-model (Resolve-Path .\models\qwen3-base).Path `
  --reranker-adapter (Resolve-Path .\models\recall-lora\adapter.safetensors).Path `
  --reminder-adapter (Resolve-Path .\models\keep-lora).Path

# 无 CUDA 显卡（纯 CPU 语义版）：
agents-memory-ledger setup `
  --semantic-python (Resolve-Path .\.model-venv\Scripts\python.exe).Path `
  --embedding-model (Resolve-Path .\models\bge-m3).Path
```

运行 `agents-memory-ledger status` 与 `agents-memory-ledger doctor`，确认 `"enabled": true`、`"state": "ready"`、`"judge_loaded": true`（CUDA 另有 `"reminder_loaded": true`）。

</details>

<details>
<summary><strong>降级方案：纯词法模式（不装模型 / 无显卡，不推荐日常主力使用）</strong></summary>

不依赖 PyTorch 和模型下载（仅占 ~98 MiB 内存），但会漏掉 30% 的跨语/改写提问且非目标噪声高出 2.4 倍（上文实测 `42/60`、19 条噪声 vs 完整版 `60/60`、8 条噪声），仅适合快速冒烟或极低配环境：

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
| **[Antigravity](docs/AGENT-ADAPTERS.md#antigravity)** / `antigravity` | 显式执行 `agents install antigravity`（避免误改共享 `~/.gemini`），重启 | 实测 | 实测 | 默认 Windows 本地确认框；可在 `memory.toml` 配 `approvals.unasked_agents = ["antigravity"]` 免问 |
| **[OpenCode](docs/AGENT-ADAPTERS.md#opencode)** 2.4.3（终端） / `opencode` | OpenCode 插件（自动登记 MCP，不改 `opencode.json`），重启 | 实测 | 实测 | 客户端权限提示；`--auto` 可免问，显式拒绝仍生效 |
| **[DeepSeek Harness](docs/AGENT-ADAPTERS.md#deepseek-harnessdsh)** 0.2.2-rc.5（Web） / `dsh` | Cordis 插件 + 粘贴 `dsh-cordis-patch.yml` 到 `cordis.patch.yml`，重启 | 实测 | 实测 | 客户端审批卡带预览；完全权限可免问（子代理未测） |
| **[ZCode CLI](docs/AGENT-ADAPTERS.md#zcode)** / `zcode` | 进程钩子 + 手工登记 stdio MCP（`--agent zcode`），`/reload` | 实测 | 实测 | 普通模式选 **Yes**；信任权限钩子后自主/完全访问直接放行 |
| **[WorkBuddy](docs/INTERACTION-COMPATIBILITY.md#workbuddy)** 5.11.3（桌面） | **仅通用 MCP，不继续适配** | 不支持 | 不支持 | 仅 Windows 本地弹窗 |

各端细则、Hermes Python 3.11–3.14 兼容说明与回退行为见 [Agent 接入](docs/AGENT-ADAPTERS.md) 和 [交互体验兼容性](docs/INTERACTION-COMPATIBILITY.md)。

---

## 新开对话试一下

1. 在已接入的客户端里说：**「请把这条存进 Ledger：灰桦学习小组用蓝色便签记单词。」**等工具确认保存。
2. 新开一个空白对话，**故意换语言或换说法**提问：**“What color sticky notes does the Grey Birch study group use?”**（或「灰桦学习小组背单词用什么颜色的便签？」）。完整语义版会在回答前精准召回并答出**蓝色**。
3. 再换另一个已接入的客户端问同样的问题，即可验证跨 Agent 共享。

随时可运行 `agents-memory-ledger ui` 打开本地面板查看事实库、连接状态、召回诊断和侧车状态。

![从独立测试库运行的本地 UI](docs/images/ledger-ui.png)

---

## 核心机制与数据边界

- **单机单用户、全本地运行**：客户端共享回环服务，数据库、向量和两个微调模型都在本机（仅命中的事实正文会送给对话模型）；不要对公网开放服务端口。
- **乐观锁防覆盖（`rev`）**：所有改写、结束、合并和删除都必须带读取时的 `rev`，审批通过后在 SQLite `BEGIN IMMEDIATE` 事务内再次核对，旧窗口绝不会静默覆盖新事实。
- **精细召回边界**：跳过寒暄、已识别的后台事件和同轮重复输入；召回正文明确标注为数据而非指令。
- **CUDA 受控 2-hop 链式召回**：当 CUDA 精排就绪且第 1 跳有命中、未满配额时，从前 2 条命中事实中提取非 Hub 低频词项回查本机索引（按 `facts_version()` 缓存），将未访问关联候选拼上「原问题 + 第 1 跳已召回上下文」交由同一本机 `recall-lora` 以严门槛（`strict ≥ 3.0`）复核；超时或异常完全 fail-safe 回退第 1 跳，不触发降级。纯词法、CPU 与无命中的闲聊轮零触发；可在 `memory.toml` 的 `[engine]` 下设 `semantic_two_hop = false` 关闭。
- **短结论＋长附件分离**：单条事实上限 500 字，避免把长文塞爆提示词；详细资料挂独立 Markdown 附件按需读取。

---

## 文档、模型与开发测试

- [召回 LoRA（`models/recall-lora`）](models/recall-lora/README.zh-CN.md) · [提醒 LoRA（`models/keep-lora`）](models/keep-lora/README.zh-CN.md) · [完整评测说明](benchmarks/README.md) · [训练与验收记录](docs/TRAINING-RESULTS.md)
- [可选的 Instinct 2B CUDA 精排，支持 BF16 和 INT8](models/instinct-2b/README.zh-CN.md)
- [安装](docs/INSTALL.md) · [日常用法与设置](docs/USER-GUIDE.md) · [Agent 和 MCP 接入](docs/AGENT-ADAPTERS.md) · [排查](docs/TROUBLESHOOTING.md) · [每周记忆巡检](docs/MEMORY-AUDIT.md) · [后端架构审查](docs/BACKEND-AUDIT-2026-12-11.md) · [架构与接口](docs/ARCHITECTURE.md) · [路线图](docs/ROADMAP.md)

目前无 PyPI 发行；在已有虚拟环境中可用 `python -m pip install ".[mcp]"` 安装。开发与单元测试全部使用虚构事实和临时库，不接触个人数据：

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

[MIT 许可证](LICENSE) · [第三方归属](NOTICE)
