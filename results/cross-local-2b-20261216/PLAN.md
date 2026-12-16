# 横评重跑第一段：Ledger 三档检索

2026-12-16 · 写给 Gemini（执行人）· 写计划的是 Claude（保管人），没有在 3080 上跑过下面任何一步

## 0. 要你做什么

在 3080 上，用同一份代码、同一批公开题，把 Ledger 的三档精排各跑一遍**检索**：

| 模式 | 精排 | 对应发布档 |
|---|---|---|
| `ledger` | Qwen3-Reranker-0.6B 原版 + `models/recall-lora/adapter.safetensors`，档位 `standard` | CPU 档（现用） |
| `ledger-2b-bf16` | Instinct 2B `37e8252` + `models/instinct-2b/adapter-24l-e2.safetensors`，档位 `instinct-2b-bf16` | 常规档 |
| `ledger-2b-int8` | 同上，档位 `instinct-2b-int8` | 4GB 档 |

题目是 LoCoMo 10 段（1,986 问）和 LongMemEval-S 的 102 题（更新题和拒答题），和 `results/full-local/`（12 月 12 日那轮横评）完全相同。

**只做检索，不调任何云端接口。** 读者和判分是第二段，由 Claude 另做（DeepSeek 订阅到期了，要换读者，对手几行也要用新读者重读，对手的检索结果已经存档，不用你重跑）。

交回逐题检索结果和运行回执（第 6 节）。不用写结论，也不用算指标。

## 1. 为什么在 3080 上跑三档

三档放在同一台机器、同一份代码上比，2B 和 0.6B 的差别才只来自模型。0.6B 那档同时是一把尺子：它和 `results/full-local/` 里 4060 跑出的存档比，差多少就是跨机器的漂移。以前同一个 0.6B 跨环境，LoCoMo 只有 1,811/1,986 题前五顺序相同。

## 2. 代码

用提交 `6ea93f97dec8764c49b126c55777af9edbf694bc` 导出的干净副本，再用工作区里改过的三个脚本覆盖。**不要用工作区本身**：里面有别人没提交的 `src/` 改动。

```bash
git archive 6ea93f97dec8764c49b126c55777af9edbf694bc | tar -x -C <导出目录>
cp benchmarks/run.py benchmarks/locomo_local.py benchmarks/lme_ledger.py <导出目录>/benchmarks/
```

覆盖后核对 SHA-256，对不上就停下来问：

| 文件 | SHA-256 |
|---|---|
| `benchmarks/run.py` | `dc0e61694061cf95213857056cd0a1621d1c089f9a0a530f092b34ca780cb057` |
| `benchmarks/locomo_local.py` | `6f88e114d865e5dcaaf3bd954ab6ad760fb2252a11e296098cd8d5961f69b111` |
| `benchmarks/lme_ledger.py` | `25aff303498b8bf19fcc885893b8b4ca492012eddaabfca2e5d997ec14951309` |

这三个文件改了什么：`locomo_local.py` 加了三档模式（`JUDGES`、`judge()`），2B 底座从环境变量 `AML_BENCH_INSTINCT` 读；`run.py` 的 `run()` 多收精排档位和提醒底座两个参数；`lme_ledger.py replay` 多了 `--mode` 和 `--out`。两个脚本起服务后都会断言服务报告的 `judge_profile` 就是这一档，档位没生效会直接报错。

2B 档也会照产品的做法加载提醒模型：0.6B 底座加 `models/keep-lora`。提醒不参与召回，这样只是让显存和产品一致。

## 3. 模型和数据

模型目录（下文记作 `$MODELS`）里要有 `bge-m3` 和 `Qwen3-Reranker-0.6B` 两个子目录。2B 底座另放一处，路径给 `AML_BENCH_INSTINCT`。

| 文件 | SHA-256 | 谁核对 |
|---|---|---|
| `bge-m3/pytorch_model.bin` | `b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38`（4060 上那份） | 你核对，记进回执。不一致就停下来问 |
| `Qwen3-Reranker-0.6B` 的权重 | `27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b` | 服务加载时自己核对 |
| 2B 底座 `model.safetensors-00001-of-00001.safetensors` | `9d1a9edc371dd1dd1b067c1302c99122b70132cb1e7d7db029047508c8028a26` | 服务加载时自己核对 |
| `models/recall-lora/adapter.safetensors` | `5cbe35ca4e4d38bc4dcbdfc607f1e7b8d12d59f9b73cde74e7eef1569e12bde8` | 在提交里，你核对一次 |
| `models/instinct-2b/adapter-24l-e2.safetensors` | `3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2` | 同上 |
| `models/keep-lora/adapter_model.safetensors` | `2f1e044da58070ccf9df9f712c6e639eab399863a205171e77198ead15ea7db6` | 同上 |

数据照 `results/full-local/METHOD.md` 的下载地址取，脚本自己核对哈希：

- LoCoMo：`locomo10.json`，SHA-256 `79fa87e9…98ff4`，`locomo_local.py` 开头会断言。路径随意，下文记作 `$D`。
- LongMemEval-S：`longmemeval_s_cleaned.json`，必须放在 `<系统临时目录>/aml-cross12/` 下（Linux 上是 `/tmp/aml-cross12/`），`lme_cases.py` 会核对哈希并断言 102 题。

## 4. 环境

- 用 3080 上以前跑过 2B 的那套 Python（有 CUDA 版 Torch 和 Transformers 5.x），再在导出副本里装项目依赖。版本照实记进回执，不用升级去对齐 4060。
- `PYTHONPATH=src:benchmarks`、`PYTHONUTF8=1`、`HF_HUB_OFFLINE=1`。清掉所有 `AGENTS_MEMORY_LEDGER_*` 和 `SEMANTIC_*` 环境变量。
- 每档开跑前看 `nvidia-smi`。卡上有别的训练或推理（例如 Codex 在训练）就等，不要去停别人的进程。卡空的时候记一次显存和利用率。
- INT8 档以前只在 Windows 原生上跑过，没在 Linux 上跑过。加载失败就把报错原样记下来，跳过这一档，**不要改 `src/`**。

## 5. 怎么跑

**一次只跑一个进程**，三档按顺序跑。不要两档同时占卡，那样延迟和显存都没法看。

### 5.1 先自检一段

```bash
python benchmarks/locomo_local.py $D $MODELS ledger 0
```

最后一行打印的是第 0 段的命中题数（199 问里正文前五至少有一条标注证据）。4060 存档 `results/locomo-dated-0-ledger.json` 是 **111**。差得多（偏离超过 11 题）就停下来问，可能是模型或代码不对。

注意：检索存档就在 `results/locomo-dated-<段>-<模式>.json`，脚本也往这个名字写。在导出副本里覆盖没关系，**不要在原工作区里跑**，否则会覆盖仓库里的存档。（`results/full-local/locomo-<段>-<模式>.json` 是读者答案，不是检索结果。）

Claude 在 4060 上用同一份脚本试跑过 `ledger-2b-int8` 第 0 段：服务报告 `judge_profile` 为 `instinct-2b-int8`，提醒模型也加载了，命中 **96** 题（比 0.6B 少，和时间测试里 2B 更挑剔一致，不是故障）。结果在本目录 `smoke-4060/`，可以拿来对你的 INT8 第 0 段。

### 5.2 正式跑

每档：

```bash
for i in 0 1 2 3 4 5 6 7 8 9; do python benchmarks/locomo_local.py $D $MODELS $MODE $i; done
python benchmarks/lme_ledger.py build      # 只在第一档之前跑一次，建 102 个题库
python benchmarks/lme_ledger.py replay --models $MODELS --mode $MODE --out <输出目录>/lme-$MODE.jsonl
```

- `--out` 一定要给一个新路径。不给的话默认写 `results/full-local/lme-ledger.jsonl`，那是存档：`replay` 是按题续跑的，见到存档里已有的题号就会跳过，0.6B 那档就会一题不跑，交回去的却是旧结果。
- LoCoMo 每段的输出在导出副本的 `results/locomo-dated-<段>-<模式>.json`，同名会覆盖。
- 某一段报错或召回降级（`run.py` 会抛 `recall failed`），那一段整段重跑。LME 中途断了可以用同一个 `--out` 续跑，回执里写明断在第几题、续了几次。
- 每档记下开始和结束时间。

预计：0.6B 每档一小时以内；2B 每次召回大约慢三到四倍，每档估计两到四小时。

## 6. 交回什么

放在本目录 `3080/` 下，按模式分子目录：

```
3080/
  ledger/          locomo-dated-0-ledger.json … locomo-dated-9-ledger.json，lme-ledger.jsonl，run.log
  ledger-2b-bf16/  同上
  ledger-2b-int8/  同上（跳过了就放一个 SKIPPED.md 写原因和报错）
  receipt.json
  sha256.json
```

`receipt.json` 要有：机器（GPU 型号、显存、驱动、系统）、Python、Torch、Transformers 版本、导出用的提交号、三个覆盖脚本的哈希、第 3 节每个文件实际算出的哈希、每档开始和结束时间、每档开跑前的 `nvidia-smi`、每段 LoCoMo 打印的命中题数、5.1 自检的两个数、LME 断了几次。`sha256.json` 列出 `3080/` 下每个文件的 SHA-256。

## 7. 边界

- 不调任何云端接口，不发读者或判分请求。不设、不打印、不询问任何密钥。
- 不改 `src/`，不改默认配置，不训练。脚本有毛病先问，不要自己改了接着跑。
- 不碰日常服务、日常数据目录和日常侧车。
- 不动原工作区里 `results/` 下已有的文件（`results/full-local/`、`results/locomo-dated-*.json` 等），只往本目录的 `3080/` 里写。
- 不提交。

## 8. 后面的事（不归你）

- **第二段：读者。** Claude 拿你交回的结果和 `results/locomo-dated-*.json`、`results/full-local/lme-*.jsonl` 里对手的检索存档，用同一个新读者把所有行重读一遍，再出横评表。用哪个读者，等用户定。
- **独立验收。** Claude 正在写一份新的干净召回验收集。写好、登记、查重以后，会另写一份任务交给你跑。题目原文不进仓库，你跑完也不要把题目贴进任何文件或对话以外的地方。
