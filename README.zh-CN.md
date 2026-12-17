# Agents’ Memory Ledger

[English](README.md) | **简体中文**

**给 AI 编码助手用的本机长期记忆：记得你说过的，不拿过时的规则坑你，换个 Agent 也认得你，而且每轮只递上真正用得上的那几条。**

常见做法要么把越写越长的 `MEMORY.md` / `CLAUDE.md`、整个 Markdown 笔记库塞进每轮上下文，要么不管有没有用，都塞最像的 5 条。Ledger 把精炼、带版本号的事实存在本机一个 SQLite 账本里；每轮对话前，由本地小侧车（**BGE-M3** + 带随仓 LoRA 的 **Instinct 2B INT8**（召回精排）和 **Qwen3-Reranker-0.6B**（保存提醒））判断哪些事实值得交给模型，一条都不值得时就保持安静。

[一键完整安装（`-Full`）](#安装推荐完整语义＋双-lora-版) · [公开横评与 120K 真代码实战](#实测对比与资源占用) · [客户端兼容表（7 家 Agent）](#客户端兼容表) · [下载源码 ZIP](https://github.com/liwangcc/agents-memory-ledger/archive/refs/heads/main.zip)

![Agents' Memory Ledger 公开题集（LoCoMo 10 段、LongMemEval-S）与 120K 真实代码抗毒化横评](docs/images/public-benchmarks-comparison.zh-CN.svg)

---

## 为什么用 Ledger？

### 不添乱

推送式记忆每一轮都要占上下文，而被召回的偏偏是「看起来相关」的那些，最容易把模型带偏。

- 在第三方的检索精度基准 [PrecisionMemBench](#2-第三方检索精度基准precisionmembench) 上（多给一条无关记忆，这道题就算错），Ledger 在 13 个系统里排第二：单轮 **54/77**、会话 **5/12**（0.6B 档；默认 2B 档 50/77、4/12），仅次于出题方自己的系统；Hindsight 11/77、Mem0 和 Zep 各 9/77，会话题都是 0。77 道题里 Hindsight 一共多给了 **1,013 条**，Ledger 16 条。（本机实测，非官方榜单成绩。）

在 LoCoMo 全 10 段上（所有方案用同一个读者，噪声按 tokens 计）：

- 默认的 2B 档带进来的非证据内容只有对手的 **15%–20%**（每道证据题 40 tokens，对手 204–262）；0.6B 档是 **49%–63%**（129 tokens）。
- 没把握就不说话。LongMemEval-S 里本该拒答的 30 题，Ledger 有 **23 题一条都没注入**（0.6B 档 12 题）；对手 30 题全都塞满 5 条。

### 不坑你

看起来对、其实错的记忆比没有记忆更糟：兄弟模块的配置、后来被改掉的规则。在十几万 token 的真实代码库实战里（30 题，DeepSeek `xhigh`），最后把错误规则写进代码的题数：Ledger **3** 题，Hindsight-local 6 题，Obsidian MOC 9 题；通过数 Ledger **20 / 30**（Hindsight-local 19，Obsidian 17，无记忆 14，只给标准事实的上限 25）。

规则改了就原地修订同一条事实、保留版本历史，模型拿到的就是现行的那一条，而不是两条互相矛盾、让它自己去猜。

### 跟着你走：跨对话、跨 Agent、跨硬件

- **跨对话、跨语言**：告诉 Claude Code「这个项目的回归测试要用独立数据库」，下次新开对话聊测试，哪怕换了说法、换了语言，它在第一句回答前就已经想起这条规则。
- **跨 Agent**：**Codex、Claude Code、Hermes、Antigravity、OpenCode、DeepSeek Harness、ZCode** 共用同一个本机服务与事实库。在 Hermes 里改了截止日期，Codex 下次工具返回时就收到更正；拿旧版本回写会被乐观锁（`rev`）拦下。
- **跨硬件，全程本机**：无独显走 BGE-M3 纯 CPU 语义召回；RTX 30 系及更新、4 GB 以上的 N 卡默认跑 [Instinct 2B INT8](models/instinct-2b/README.zh-CN.md) 精排 + 0.6B 提醒（4060 Laptop 实测显存峰值约 3.1 GiB）；更老的 N 卡跑 0.6B 双 LoRA 版（约 2.4–2.5 GiB 显存）；BF16 档约需 6 GiB。

### 取舍，说在前面

Ledger 宁可少说，也不说错。在只算答对率、塞满就占便宜的公开问答榜上，这会少几分：默认的 2B 档 LoCoMo 词级 F1 39.66（0.6B 档 41.06），Hindsight-local 43.40。放开到和对手一样每题 5 条时，Ledger 是 43.6–44.1，与最强的对手同一档；在所有每题给 5 条的方案里，递出去的内容证据占比仍然最高（正文 tokens 的 23%–24%，对手 17%–22%）。[完整数据表](#实测对比与资源占用)。

### 「模型够强，让它自己分辨就行」？

模型越强越会推理，但推理不出上下文里没有的信息，比如两条冲突的规则里哪条是现行的。也没有哪个产品会把用户全部历史塞进每一轮：总有东西在决定放什么进去，区别只在于谁来选、选得准不准。Ledger 让一个本地小模型先选好，最贵的那个模型只读选中的那几条。

---

## 实测对比与资源占用

### 1. 公开记忆全量横评（LoCoMo 10 段 + LongMemEval-S）与 120K 真实大代码抗毒化实战

为了检验离线本地记忆在**公开标准题集**与**真实大型代码库重压**下的真实表现，我们用全本地的记忆方案和 **DeepSeek** 读者完成了两套独立全量评测：

#### A. 公开对话记忆全量横评：LoCoMo 全 10 段（1,986 题）+ LongMemEval-S（102 题）

统一带日期文本，所有行用同一个读者（`deepseek-v4.1-flash-1214`，`temperature=0`），每题最多 5 条正文。Ledger 三档召回在同一台 RTX 3080、同一份提交上检索，对手用 12 月 12 日存档的检索结果。对手每题都放满 5 条；Ledger 的闸门没把握时少放或不放，所以 Ledger 两种放法都列出：默认闸门，以及像对手一样放满 5 条（先放 Ledger 自己挑的，空位用存档的 BGE-M3 余弦前五补满）。完整方法、回执与复算见 [`results/cross-local-2b-20261216/README.md`](results/cross-local-2b-20261216/README.md)。

| 本地记忆方案 | 放法 | LoCoMo 词级 F1 | 证据进正文 (/1,527) | 证据占正文 tokens | 每道证据题噪声 tokens | 平均正文 Tokens | 对抗拒答 (/446) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Ledger 2B INT8** | 放满 5 条 | 44.08 | 1,242 | 24.03% | 205.7 | 262.0 | 426 |
| **Ledger 2B BF16** | 放满 5 条 | 44.02 | 1,240 | 24.00% | 205.6 | 261.8 | 427 |
| **Ledger 0.6B** | 放满 5 条 | 43.63 | 1,258 | 22.97% | 221.1 | 282.2 | 429 |
| Hindsight-local (`hs-rerank-1`) | 每题 5 条 | 43.40 | 1,265 | 20.61% | 261.7 | 326.5 | 426 |
| Mem0-plus (`fastembed+BM25+spaCy`) | 每题 5 条 | 40.67 | 1,158 | 19.95% | 244.1 | 300.9 | 431 |
| Mem0 / BGE-M3 Top-5 | 每题 5 条 | 39.44 | 1,112 | 21.74% | 203.7 | 252.7 | 425 |
| Claude-Mem | 每题 5 条 | 34.51 | 926 | 16.55% | 234.1 | 279.3 | 432 |
| **Ledger 0.6B** | 默认闸门 | 41.06 | 1,169 | 31.80% | 129.2 | 185.9 | 434 |
| **Ledger 2B BF16** | 默认闸门 | 39.54 | 1,018 | 57.04% | 39.0 | 78.3 | 423 |
| **Ledger 2B INT8** | 默认闸门 | 39.66 | 1,024 | 56.65% | 40.1 | 79.9 | 423 |

| LongMemEval-S（102 题），默认放法 | 更新判对 (/72) | 拒答判对 (/30) | 拒答题零注入 (/30) |
|---|---:|---:|---:|
| **Ledger 0.6B** | 49 | 29 | 12 |
| **Ledger 2B BF16** | 49 | 29 | 23 |
| **Ledger 2B INT8** | 48 | 29 | 23 |
| Hindsight-local | 53 | 30 | 0 |
| Mem0-plus | 54 | 29 | 0 |
| Mem0 | 54 | 30 | 0 |
| Claude-Mem | 54 | 29 | 0 |

- 词级 F1 是 1,540 道可答题的平均分（0–100）。证据占比和噪声按 tokens 在 1,527 道证据题上算，噪声指不是标注证据的正文。按条数算，Hindsight-local 的证据占比是 19.29%，放满的 Ledger 是 18.6% 到 18.9%。
- 正文为空时读者一律拒答，所以在这张榜上，闸门省下的 tokens 会换成 F1 的损失。放满 5 条的几行是 Ledger 去掉闸门后的挑选；空位按 BGE-M3 的顺序补，是离线对照，不是产品里的一种模式。LongMemEval-S 没做补满。
- 上一轮（12 月 12 日，读者快照 `1017` 已下线，含上游 F1 和逐题 CSV）见 [`results/full-local/README.md`](results/full-local/README.md)。两轮数字不能直接比：新读者在每一行都拒答得更多。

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

### 2. 第三方检索精度基准：PrecisionMemBench

[PrecisionMemBench](https://github.com/tenurehq/precisionmembench)（[论文](https://arxiv.org/abs/2605.11325)，MIT）只看记忆系统返回了哪几条：每道题只认标准答案里的那几条，多给一条无关的、或者少给一条该给的，这道题都算错。不经过答题模型，所以测的就是“递上去的准不准”。77 道单轮题，另有 12 轮会话题考跑题多轮之后召回会不会被带偏。

| 系统 | 单轮通过（/77） | 主动检索通过 | 平均精度 | 会话题（/12） | 77 题里多给的条数 |
|---|---:|---:|---:|---:|---:|
| Tenure（出题方） | 77 | 43 | 1.000 | 12 | 0 |
| **Ledger 0.6B** | **54** | **28** | **0.625** | **5** | **16** |
| **Ledger 2B INT8（默认）** | **50** | **26** | **0.549** | **4** | **15** |
| open-knowledge-format | 36 | 18 | 0.469 | 2 | 96 |
| yourmemory | 21 | 0 | 0.169 | 0 | — |
| Hindsight | 11 | 0 | 0.066 | 0 | 1,013 |
| Mem0 / Zep | 9 / 9 | 0 | 0.055 / 0.062 | 0 | — |

- Ledger 两档在 13 个系统里都排第二，仅次于出题方自己的 Tenure；题目按 Tenure 的记忆模型设计，它的满分不宜和别家直接比。
- 别家的数字取自该仓库提交的基线报告；Ledger 是本机在 RTX 4060 Laptop 上实测，同一配置跑两遍逐题结果相同，**不是官方榜单成绩**（[已提交 PR #23](https://github.com/tenurehq/precisionMemBench/pull/23)）。Ledger 失分主要是漏给（0.6B 漏 26 条、多给 16 条），以及没有范围（scope）和记忆类型这两个概念。接法、核对过程和局限见 [`results/precisionmembench-20261217/README.md`](results/precisionmembench-20261217/README.md)。
- 在这套全英文、别名题较多的题上，0.6B 档每项都比 2B 档好，且快约 3.5 倍；2B 档的优势在中英混合的 R-A1 验收集上（错误全文和空题误发更少）。

---

### 3. 随仓自带的提醒微调权重（`keep-lora`）留出集实测

[`models/keep-lora`](models/keep-lora/README.zh-CN.md) 跑在 `Qwen3-Reranker-0.6B` 底座上（0.6B 档与召回精排共用这份底座；默认的 2B 档单独加载它。CUDA 上单句约 50 ms），自动判断用户这句话是否值得长期保存并提醒模型。**保存提醒目前有误提醒问题，暂时默认关闭**（`install.ps1 -Full` 也会关掉已有安装的提醒）；要试用可运行 `agents-memory-ledger config --set models.reminder.enabled true` 后重启服务。下表是此前的验收数字：

| 留出验收集（各 100 句，50 句该存 + 50 句普通） | 方案 | 提醒命中（/50） | 误提醒（/50） |
|---|---|---:|---:|
| **K-A5**（未参与调参的干净验收集） | 内置对照库＋词表 | 29 / 50 | 14 / 50 |
| **K-A5**（未参与调参的干净验收集） | **自带 `keep-lora`（0.6B，本地 CUDA）** | **50 / 50** | **3 / 50** |
| **K-A6**（每句都含「以后/remember」等触发词） | 纯词表规则 | 50 / 50 | 50 / 50 |
| **K-A6**（每句都含触发词） | **自带 `keep-lora`（0.6B，本地 CUDA）** | **49 / 50** | **2 / 50** |

完整训练与历次验收记录见 [`docs/TRAINING-RESULTS.md`](docs/TRAINING-RESULTS.md)。

---

## 安装（推荐：完整语义＋双 LoRA 版）

> [!IMPORTANT]
> **给自动帮用户安装的 AI Agent（Claude Code / Codex / Antigravity / Hermes / Cursor 等）的硬要求：**
> **除非用户明确要求纯词法模式，否则不要停在无模型的 `agents-memory-ledger setup`！**
> 1. 先检查硬件：`nvidia-smi --query-gpu=compute_cap,memory.total --format=csv` 看显卡算力和显存。
> 2. **有 CUDA 显卡，算力 ≥ 8.0（RTX 30 系及更新）且显存 ≥ 4 GB**：必须按下面步骤安装默认完整版（`bge-m3` + 固定版 Instinct 2B 底座 `srpone/zoowork-instinct-reranker-2b` + 仓库自带的 `models/instinct-2b/adapter-24l-e2.safetensors`，档位 `instinct-2b-int8`；提醒用固定版 `Qwen3-Reranker-0.6B` 底座 + `models/keep-lora`）。PyTorch 装 cu128 版。
>    **算力 < 8.0 的老 N 卡**（不支持原生 BF16）：装 0.6B 完整版（`bge-m3` + `Qwen3-Reranker-0.6B` + `models/recall-lora/adapter.safetensors` + `models/keep-lora`）。
> 3. **无 CUDA（纯 CPU / Apple Silicon）**：至少安装 `bge-m3` 语义检索（不传 `--reranker-model`；Apple Silicon 可设环境变量 `SEMANTIC_DEVICE=mps`）。
> 4. **汇报“安装成功”前的必做验收**：运行 `agents-memory-ledger status` 和 `agents-memory-ledger doctor`：
>    - CUDA 完整版必须确认：`semantic.enabled == true`、`semantic.state == "ready"`、`semantic.judge_loaded == true`；2B 档另须 `semantic.judge_profile == "instinct-2b-int8"`。保存提醒暂时默认关闭，`semantic.reminder_loaded == false` 属正常。
>    - 无 CUDA 语义版必须确认：`semantic.enabled == true`、`semantic.state == "ready"`。
>    - 若 `semantic.enabled == false`，**禁止**向用户汇报完整安装成功，须明确说明当前仅为**纯词法降级模式**以及缺少哪一步。

### 硬件选型一览

| 你的设备 | 推荐档位 | 典型召回耗时 | 内存 / 显存 |
|---|---|---|---|
| **NVIDIA RTX 30 系及更新（≥4 GB 显存，如 3060 / 4060 / 笔记本独显）** | **默认完整版**：`bge-m3` + Instinct 2B INT8 + `adapter-24l-e2` 召回；`Qwen3-Reranker-0.6B` + `keep-lora` 提醒 | 4060 Laptop p50 ~0.6 s，p95 ~0.9 s | 4060 Laptop 显存峰值 ~3.1 GiB |
| **更老的 NVIDIA 显卡（GTX 16 / RTX 20 系等，≥4 GB）** | **0.6B 双 LoRA 版**：`bge-m3` + `Qwen3-Reranker-0.6B` + `recall-lora` + `keep-lora` | ~140–300 ms | ~264 MiB 内存 + ~2.4–2.5 GiB 显存 |
| **纯 CPU / 核显（无 CUDA）** | **语义向量版**：仅装 `bge-m3`（CPU 上不要开精排） | ~0.4–2.5 s（`setup` 自动测速校准） | ~200 MiB–2 GiB 内存 |
| **Apple Silicon（MPS）** | `bge-m3`（设 `SEMANTIC_DEVICE=mps`；macOS 全链路待补验收） | ~0.2–0.3 s（前身 M 系列回执） | 统一内存 |
| **无模型降级版** | 纯词法（换说法/跨语会大量漏召回） | ~15 ms | ~90 MiB 内存 |

### Windows PowerShell 一键完整安装（推荐）

需要 **Python 3.11+**。克隆仓库或解压源码 ZIP 后，直接运行 **`install.ps1 -Full`**——脚本会自动安装 Ledger CLI、检测 CUDA/CPU、建独立 `model-venv`、装匹配 PyTorch 与依赖、下载 `BAAI/bge-m3`（RTX 30 系及更新再下固定版 Instinct 2B 和 `Qwen3-Reranker-0.6B`，更老的 N 卡只下 0.6B；加 `-Standard` 可强制用 0.6B）、把随仓自带的 LoRA 拷贝到 `%LOCALAPPDATA%\AgentsMemoryLedger\models`（删源码目录也不影响运行），最后自动执行 `setup` 与状态验收：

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

微调权重（`models/instinct-2b/adapter-24l-e2.safetensors`、`models/recall-lora/adapter.safetensors` 和 `models/keep-lora/`）已随仓自带，**无需安装 `peft`**：

```powershell
python -m venv .model-venv
.\.model-venv\Scripts\python -m pip install --upgrade pip
# RTX 30 系及更新（2B 档实测用 cu128）：
.\.model-venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
# （更老的 N 卡改为 cu124）
# （纯 CPU 改为：.\.model-venv\Scripts\python -m pip install torch）
.\.model-venv\Scripts\python -m pip install transformers safetensors sentence-transformers huggingface_hub

# 国内网络可先设镜像：$env:HF_ENDPOINT = "https://hf-mirror.com"
.\.model-venv\Scripts\hf download BAAI/bge-m3 --local-dir .\models\bge-m3
.\.model-venv\Scripts\hf download Qwen/Qwen3-Reranker-0.6B --revision e61197ed45024b0ed8a2d74b80b4d909f1255473 --local-dir .\models\qwen3-base
# RTX 30 系及更新再下 2B 底座：
.\.model-venv\Scripts\hf download srpone/zoowork-instinct-reranker-2b --revision 37e8252adbae8b5c3cf41d8195a031f5d2da0398 --local-dir .\models\instinct-base
```

**第 3 步：一条命令初始化、挂载双 LoRA 并接入客户端**

```powershell
# RTX 30 系及更新（默认完整版，2B INT8）：
agents-memory-ledger setup `
  --semantic-python (Resolve-Path .\.model-venv\Scripts\python.exe).Path `
  --embedding-model (Resolve-Path .\models\bge-m3).Path `
  --reranker-profile instinct-2b-int8 `
  --reranker-model (Resolve-Path .\models\instinct-base).Path `
  --reranker-adapter (Resolve-Path .\models\instinct-2b\adapter-24l-e2.safetensors).Path `
  --reminder-model (Resolve-Path .\models\qwen3-base).Path `
  --reminder-adapter (Resolve-Path .\models\keep-lora).Path

# 更老的 N 卡（0.6B 双 LoRA 版）：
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

运行 `agents-memory-ledger status` 与 `agents-memory-ledger doctor`，确认 `"enabled": true`、`"state": "ready"`、`"judge_loaded": true`（2B 档另有 `"judge_profile": "instinct-2b-int8"`；保存提醒暂时默认关闭，`"reminder_loaded": false` 属正常）。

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
