# 召回、资源与微调证据

[English](README.en.md) | **简体中文**

先区分两组结果：**首发 Ledger 的实时服务测量**，以及**前身日常插件与 Holographic 原版的历史对照**。两组不能混成一张榜，也不能用检索结果推断最终模型回答正确率。

## Ledger 0.1.0：100 题外部三方对照（Ledger vs 上游 Holographic vs Obsidian）

[合成双语与干扰题集](synthetic-semantic.json)包含 30 条 100% 虚构的工程规范、60 道正例提问（含具名提问与无词面重合的跨语改写提问）以及 40 道无关或近词干扰负例。在同一批 100 题上实跑三方系统（Windows / RTX 4060 Laptop GPU）：

- **Agents' Memory Ledger 0.1.0**（[`run.py`](run.py)）：隔离临时库回环服务，分纯词法、仅 BGE-M3、完整双 LoRA 栈三档；
- **上游 Holographic `v0.30.1`**（[`run_holographic.py`](run_holographic.py)）：未修改的上游 provider（`76689f95`），分别测无关键词与带相同关键词；
- **Obsidian 目录＋常驻 MOC 图谱**（[`run_obsidian.py`](run_obsidian.py)）：按 X（Karpathy LLM Wiki）、YouTube（MOC + `CLAUDE.md`）、抖音/B站主流教程搭建双目录（`notes/engineering/` + `notes/operations/`，30 篇带 frontmatter 与 `[[双链]]` 的 Markdown 笔记）+ 常驻 `index.md`（826 tokens），经 **Hermes CLI**（`deepseek-v4.1-flash-1017`，`--reasoning none`，`--ignore-rules -t file`）隔离执行。

| 实测方案 | 召回 Hit@5 (/60) | 精确率 / SNR | 非目标事实 | 负例误召回 (/40) | 检索延迟 P50 / P95 | 记忆 Token 开销 / 题 | 额外工具调用 | 本地内存 / 显存 | 回执 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Ledger 完整双 LoRA 栈（CUDA）** | **60 / 60 (100.0%)** | **88.2% (7.50:1)** | **8** | 8 / 40 | **140.8 / 165.8 ms** | **~29 tokens** | **0** | 264.1 MiB / 2.37 GiB | [回执](results/windows-semantic-bench-full.json) |
| Ledger 仅 BGE-M3（CUDA） | 57 / 60 (95.0%) | 72.2% (2.59:1) | 22 | 18 / 40 | 52.4 / 71.8 ms | ~33 tokens | **0** | 205.3 MiB / 1.21 GiB | [回执](results/windows-semantic-bench-embedding.json) |
| Ledger 纯词法（无模型） | 42 / 60 (70.0%) | 68.9% (2.21:1) | 19 | 15 / 40 | 24.6 / 29.9 ms | ~26 tokens | **0** | 98.4 MiB / 0 | [回执](results/windows-semantic-bench-lexical.json) |
| 上游 Holographic `v0.30.1` + `bge-m3` 向量离群门（同关键词） | 49 / 60 (81.7%) | 70.0% (2.33:1) | 21 | 17 / 40 | 29.6 / 50.0 ms *(进程内+HTTP)* | ~29 tokens | **0** | ~1.2 GiB 显存 | [回执](results/windows-semantic-bench-holographic-emb-kw.json) |
| 上游 Holographic `v0.30.1` + `bge-m3` 向量离群门（无关键词） | 49 / 60 (81.7%) | 72.1% (2.58:1) | 19 | 15 / 40 | 30.3 / 54.0 ms *(进程内+HTTP)* | ~29 tokens | **0** | ~1.2 GiB 显存 | [回执](results/windows-semantic-bench-holographic-emb-nokw.json) |
| 上游 Holographic `v0.30.1`（纯词法，同关键词） | 42 / 60 (70.0%) | 68.9% (2.21:1) | 19 | 15 / 40 | 3.7 / 5.8 ms *(进程内)* | ~26 tokens | **0** | 进程内 | [回执](results/windows-semantic-bench-holographic-kw.json) |
| 上游 Holographic `v0.30.1`（纯词法，无关键词） | 42 / 60 (70.0%) | 71.2% (2.47:1) | 17 | 13 / 40 | 3.6 / 5.4 ms *(进程内)* | ~25 tokens | **0** | 进程内 | [回执](results/windows-semantic-bench-holographic-nokw.json) |
| Obsidian + 常驻 MOC *(Hermes CLI)* | 59 / 60 (98.3%) | 98.3% (59.0:1) | 1 | 1 / 40 | **6,726 / 8,207 ms** *(读笔记时)* | **+4,192 净增输入 tokens** *(总计 881,896)* | **63** | 0 *(云端模型)* | [回执](results/windows-semantic-bench-obsidian-hermes.json) |

Obsidian 口径补充：Hermes 无记忆空跑基线为 4,458 输入 tokens，常驻 MOC 固定占 826 tokens（`cl100k_base`），100 题累计注入 **82,600 tokens / 2,940 条无关目录项**（全部 40 道负例同样每轮吃满 826 tokens 目录噪声），共发生 63 次文件工具调用、净增输入 419,228 tokens（含单轮前缀缓存命中 `cache_read = 834,944`），整轮端到端耗时 P50 8,410 ms / P95 11,400 ms。按 Token 有效信号比（目标事实正文 tokens / 记忆相关总开销 tokens）计：Ledger 完整栈为 **50.0%**（1,444 / 2,888），Obsidian 仅计常驻 MOC 为 **1.7%**（1,418 / 84,018），计入全部净增输入仅 **0.34%**（1,418 / 419,228）。此外，由于 Obsidian 依赖模型主动查阅（拉取式），单问干净环境测出的 59/60 属于乐观上限——真实长任务上下文越复杂，模型越容易忽略查库；而 Ledger 与 Holographic 为对话前自动注入（推送式），不依赖模型自觉。

复跑与验算命令：

```bash
# Ledger（纯词法 / 完整双 LoRA）
python benchmarks/run.py --fixture benchmarks/synthetic-semantic.json --repeats 1 > lexical.json
python benchmarks/run.py --fixture benchmarks/synthetic-semantic.json --repeats 1 \
  --semantic-python <模型Python> --embedding-model <bge-m3目录> \
  --reranker-model <qwen3-base目录> \
  --reranker-adapter models/recall-lora/adapter.safetensors \
  --reminder-adapter models/keep-lora > full.json
python benchmarks/run.py --fixture benchmarks/synthetic-semantic.json --verify benchmarks/results/windows-semantic-bench-full.json

# 上游 Holographic v0.30.1（纯词法 / 开启原生 BGE-M3 向量离群门）
python benchmarks/run_holographic.py --fixture benchmarks/synthetic-semantic.json > holo-kw.json
python benchmarks/run_holographic.py --fixture benchmarks/synthetic-semantic.json --embedding-model <bge-m3目录> > holo-emb-kw.json
python benchmarks/run_holographic.py --fixture benchmarks/synthetic-semantic.json --embedding-model <bge-m3目录> --no-keywords > holo-emb-nokw.json

# Obsidian 目录 + 常驻 MOC（需本机安装 Hermes CLI）
python benchmarks/run_obsidian.py --fixture benchmarks/synthetic-semantic.json --hermes hermes --workers 4 --out obsidian.json
```

## 逐题检查召回回退

在改动前后使用同一份题库、模型、设备和重复次数。以下命令从仓库根目录运行，实测需要 `psutil`。先在基线版本生成第一份回执，换到待测版本后执行第二条。两份回执都已保存时，用第三条离线复查。

```bash
python benchmarks/run.py --fixture benchmarks/synthetic-semantic.json --repeats 3 > before.json
python benchmarks/run.py --fixture benchmarks/synthetic-semantic.json --repeats 3 --baseline before.json > after.json
python benchmarks/run.py --fixture benchmarks/synthetic-semantic.json --verify after.json --baseline before.json
```

上例走纯词法。验证 CUDA 第二跳时，给前两条命令加上文的完整模型参数，并另跑一组 [双跳题](synthetic-two-hop.json)。这组小样本含三道需要两条事实的提问、三道直接提问和三道同名干扰题。

`--baseline` 核对题库哈希、题序、运行模式和轮数，再比较每轮每题。原有目标丢失、排名下降、新增非目标正文或新出现的无关指针都会返回非零退出码，错误信息给出轮次、题号和事实 ID。原有的目标指针可以升级为正文。脚本不会校验模型文件的内容哈希。

公开回执的 `summary` 保留首轮准确率与所有轮次的计时口径。新版逐行记录前五条正文、后续正文和指针。旧基线缺少后两项时，只能对比前五条正文。

## Ledger 0.1.0：端到端真实任务实测（60 条记忆 / 10 道独特项目任务）

[端到端任务集](real-tasks.json)在 60 条 100% 虚构记忆中埋入 10 条无法靠常识猜出的独特工程约束（自定义测试端口 `55432`、深色背景色值 `#1E1D1B`、对象桶 `archive-ro`、`Mailpit:1025`、事故频道 `#inc-bridge`、死信队列 `dlq-urgent`、`UPDATE_GOLDEN=1`、周五 `16:00` 发版冻结、`Okabe-Ito` 调色板、`20` 分钟硬件密钥超时），使用同一 **Hermes CLI**（`deepseek-v4.1-flash-1017`，`--reasoning none`）对比无记忆、Ledger 完整双 LoRA（推送式）与 Obsidian 60 篇常驻 MOC（拉取式）：

| 对照组（60 条记忆 / 10 道任务） | 任务通过 | 检索耗时 P50 | 整轮耗时 P50 | 10 题总耗时 | 10 题总 Token | 平均 Token / 题 | 回执 |
|---|---:|---:|---:|---:|---:|---:|---|
| 无记忆基线 | 1 / 10 (10%) | — | 5.51 s | 108.9 s | 44,673 | 4,467 | [回执](results/windows-real-tasks-comparison.json) |
| **Ledger 完整双 LoRA（推送式）** | **10 / 10 (100%)** | **0.20 s** | **5.56 s** | **70.2 s** | **48,557** | **4,856** | [回执](results/windows-real-tasks-comparison.json) |
| Obsidian 60 篇 MOC（拉取式，常驻 1,466 tok） | 10 / 10 (100%) | **6.28 s** | **8.62 s** | 89.5 s | **124,760** | **12,476** | [回执](results/windows-real-tasks-comparison.json) |

复跑命令：

```bash
python benchmarks/run_real_tasks.py --hermes hermes \
  --semantic-python <模型Python> --embedding-model <bge-m3目录> \
  --reranker-model <qwen3-base目录> \
  --reranker-adapter models/recall-lora/adapter.safetensors \
  --reminder-adapter models/keep-lora --out real-tasks.json
```

## Ledger 0.1.0：不下载模型的回环冒烟测试

[合成输入和标签](synthetic.json)包含 8 条虚构事实、10 条有目标问题和 2 条无须召回的负例，覆盖中文、英文、跨语关键词和近邻干扰；无真实学习者或个人库资料。

| 实测项 | Windows / i7-12650H / Python 3.14.6 / 纯词法 |
|---|---:|
| 命中@5（有答案题） | 10 / 10 |
| 无目标但有输出 | 0 / 2 |
| 前五中展示的非目标事实 | 0 |
| 热态服务往返延迟（120 次串行） | P50 15.059 ms / P95 26.821 ms |
| 冷启动到服务可达（一次） | 835.429 ms |
| 服务进程采样峰值 RSS | 89.85 MiB |
| 热态批次服务 CPU 时间 / 墙钟 | 0.3438 s / 1.7596 s |

[逐次回执](results/windows-lexical.json)。计时包含本地 HTTP 往返，不含宿主、主模型、浏览器或可选模型进程；RSS 是服务进程采样值，不是整机占用或最小配置。小样本只用于安装冒烟和复算示例；不是召回质量排名。

```bash
python -m pip install ".[mcp]" psutil
python benchmarks/run.py --repeats 10 > lexical.json
python benchmarks/run.py --verify benchmarks/results/windows-lexical.json
```

## 同题对照：前身 vs Holographic（历史 618 行）

来源：[冻结的对照报告与方法](https://github.com/liwangcc/hermes-optimization/blob/9305d5112f2b461d1a4704db269a670638a56924/memory/recall-race/VS-OFFICIAL.md)。同一批 618 行（其中 300 道有标准答案），只数展示全文，指针另计；公平基线是**带同一套关键词**的 Holographic 主线（当时的 v0.31.4，`67229de`），这不是与最新版的比较。

| 当时的实验臂 | 命中@5 | 展示 | 非目标 | 噪声行 | 混淆行 |
|---|---:|---:|---:|---:|---:|
| Holographic 原版，不带关键词 | 206 / 300 | 1139 | 915 | 142 | 45 |
| Holographic 原版，带关键词 | 244 / 300 | 1273 | 1004 | 155 | 52 |
| 前身日常版，开复核（当时 CUDA 读取策略） | 273 / 300 | 822 | 524 | 129 | 31 |
| 前身日常版，LoRA + 重拟合系数 | 276 / 300 | 673 | 365 | 122 | 31 |

命中@5 按题计，前五包含任一目标即算命中；非目标按展示事实条数计；噪声行是没标签目标/闲聊却展示事实的查询；混淆沿用各数据集的干扰项定义。日常版虽然提高了总体命中，并未满足上游「一个目标都不丢」门禁。不要外推到长库、自然对话、所有语言或当前 Ledger 二进制。

原版两臂用 [逐题行](https://github.com/liwangcc/hermes-optimization/tree/9305d5112f2b461d1a4704db269a670638a56924/memory/recall-race/vs-official/rows) 和 `pack/labels.json` 已复算。把那个仓库检出到上面的固定 SHA，再运行 `python benchmarks/recount_holographic.py <检出>/memory/recall-race`。日常版历史结果来自冻结回放，LoRA 与微调前的数字可对照 [原始输出](https://github.com/liwangcc/hermes-optimization/blob/9305d5112f2b461d1a4704db269a670638a56924/memory/recall-race/finetune/receipts/subset-618.txt)；旧实验完整 harness 未公开，不能只靠公开工件从零重跑日常臂。

## 可选语义侧车：CPU、CUDA、MPS

| 路线 | 如何选 | 依据与边界 |
|---|---|---|
| 纯词法 | 默认；没有 Torch 或 GPU 也能用 | 当前 Ledger 的实测见上表 |
| BGE-M3 + Qwen3-Reranker-0.6B，CUDA | 普通方式启动；PyTorch 可用 CUDA 时自动选 | 前身在 RTX 4060 笔记本上，热 `/judge` 两档约 0.24 / 0.38 秒；不是当前 Ledger 端到端数字 |
| 同样的模型，CPU | 无 CUDA 默认走 CPU；或给服务继承 `SEMANTIC_DEVICE=cpu` | 前身在同机 CPU 的 123 题整轮召回中位 1.1 秒、P95 2.7 秒；较长候选可能超预算 |
| Apple Silicon MPS | 给服务继承 `SEMANTIC_DEVICE=mps`；PyTorch 必须支持 MPS | 前身的一台 M5 用户回执：本地召回 0.18～0.27 秒，热 `/judge` 0.08～0.33 秒；**当前 Ledger 未在 Mac 上重测** |

历史耗时和测量口径见 [前身的平台实测](https://github.com/liwangcc/hermes-optimization/blob/9305d5112f2b461d1a4704db269a670638a56924/docs/platforms.md#复核召回在没有-cuda-的机器上)。BGE-M3 权重约 2.3 GB；当时的 Qwen3-0.6B 合并权重约 1.2 GB。**权重文件大小不是 RAM/VRAM 需求**；CUDA 上的实测内存和显存见本文开头的表；其他设备没有本版的分设备测量，不写成固定占用。Ledger `setup` 会加载、计时并报告当前侧车与精排是否在预算内；[使用手册](../docs/USER-GUIDE.md#语义召回)有模型路径和诊断字段。修改设备环境变量后需要重启 Ledger 服务才能让新的侧车继承它。

## Qwen3 复核器的 LoRA 实验

只替换复核打分器，不改召回规则。[冻结的训练方法、合成数据、留出分数和系数](https://github.com/liwangcc/hermes-optimization/tree/9305d5112f2b461d1a4704db269a670638a56924/memory/recall-race/finetune)在 `hermes-optimization` 公开；该前身仓库不分发合并权重；Ledger 现提供[同一实验的 LoRA 权重和合并脚本](../models/recall-lora/README.zh-CN.md)，训练器和本地 harness 不随本仓库分发。

| 项目 | 方法与结果 |
|---|---|
| 训练数据 | 30 个自写合成库，每库 24 条事实、36 条消息；27 个训练（23,328 对），每第 10 个库留出（3 个库、2,592 对、87 个目标答案）。官方题集不参与 LoRA 训练。 |
| 训练配置 | 原版 Qwen3-Reranker-0.6B，逐层 `q_proj` / `v_proj` LoRA，r=16、α/r=2、float32；3 轮、batch 8、lr 1e-4，yes/no logit 差的 BCE。 |
| 留出打分 | 2,592 对上 AUC **0.9919 → 0.9976**。不是官方题集成绩。 |
| 同题对照 | 上节同一批 618 行：微调前 **273/300**、非目标 **524**；LoRA + 重拟合三系数 **276/300**、非目标 **365**。仍丢 1 个原版目标，未过零丢失门禁。 |
| 只换权重、不改系数 | **272/300**、展示 **565**、非目标 **263**、丢 **3** 个原版目标。重拟合的增益不能全归因于 LoRA。 |
| 全 6 集池 | 460 道有目标、8,389 对：AUC **0.9787 → 0.9864**，命中 **433 → 436**（重拟合），非目标 **564 → 389**。含开发池，不能当作独立留出成绩。 |

原始输出固定在同一提交：[618 行子集](https://github.com/liwangcc/hermes-optimization/blob/9305d5112f2b461d1a4704db269a670638a56924/memory/recall-race/finetune/receipts/subset-618.txt)、[各池完整回执](https://github.com/liwangcc/hermes-optimization/blob/9305d5112f2b461d1a4704db269a670638a56924/memory/recall-race/finetune/receipts/all-pools.txt)。这些是前身合成题的历史结果，不是当前 Ledger 的新测量，也不证明真实个人库或多轮任务的最终回答正确率。

**本仓库随仓分发两份约 9 MB 的微调 LoRA（[`models/recall-lora`](../models/recall-lora/README.zh-CN.md) 与 [`models/keep-lora`](../models/keep-lora/README.zh-CN.md)），不包含官方底座模型或自动下载。** 准备好模型 Python 与本地底座目录后，可用 `setup --semantic-python ... --embedding-model ... --reranker-model ... --reranker-adapter ... --reminder-adapter ...` 一条命令启用并实测校准；详见[安装说明](../docs/INSTALL.md)与[语义召回](../docs/USER-GUIDE.md#语义召回)。
