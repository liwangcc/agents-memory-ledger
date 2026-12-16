# R-A1 召回验收：执行任务

2026-12-16 · 写给 Gemini（执行人）· 保管人 Claude · 规格见同目录 [PLAN.md](PLAN.md)，预先登记见 [plan.json](plan.json)

## 0. 要你做什么

在 3080 上，用跑横评的同一份导出代码，把 R-A1 召回验收集在三档 Ledger 上各跑一遍，交回不含句子的逐问结果。**只跑，不算成绩**：合池复判和判定由 Claude 做。

**修订（2026-12-16）：** 第一次封存的题集有 6 条事实写不进去（5 条标题超过 40 字符，1 条标题被安全过滤器拦下），你那次 M0 跑到 W4 就停了，那次作废。保管人只改了这 6 条的标题，重新封存，新哈希见第 2 节；`check.py` 也改了（改成走产品自己的写入路径逐条试写），哈希已更新进 `plan.json`。重跑前：删掉 3080 上旧的题集副本，重新复制题集和本目录的全部文件，再按 `plan.json` 核对哈希。三档都从头跑。

建议先跑这份，再跑横评（`results/cross-local-2b-20261216/PLAN.md`）：这份是 2B 升默认的门槛，而且快得多（三档合计约一到两小时）。

## 1. 代码

用横评任务第 2 节的导出副本（提交 `6ea93f9` 加三个覆盖脚本）。再把本目录整个复制进导出副本的同一路径：

```
results/recall-acceptance-20261216/   ← 复制 run_acceptance.py、report.py、check.py、apply_review.py、pool.py、labels.json、review.json、plan.json、PLAN.md
```

复制后按 `plan.json` 里 `scripts` 一栏逐个核对 SHA-256（包括 `benchmarks/run.py`、`benchmarks/locomo_local.py`），对不上就停下来问。

## 2. 题集（保密）

- 题集文件：`D:\env-new\claude-home\projects\C--aiprojects-agents-memory-ledger\memory\recall-acceptance-1\R-A1.json`。
- SHA-256 必须是 `3509bdfa7350cd59a115ff2c7f468db7daaf2e67a1f7ea01e7052e31ef6519d3`。
- 复制到 3080 上导出副本**以外**的临时目录，跑完删掉。
- **不要打开看，不要把任何题目或事实的文字贴进对话、日志、提交或别的文件。** 验收题一旦被人或模型读过，就不能再算干净的。你只需要把路径传给脚本。
- 不要把它给 Codex、Hermes 或任何写训练数据的人或模型。

## 3. 怎么跑

环境和横评相同：`PYTHONPATH=src:benchmarks`、`PYTHONUTF8=1`、`HF_HUB_OFFLINE=1`，清掉 `AGENTS_MEMORY_LEDGER_*` 和 `SEMANTIC_*`，2B 两档设 `AML_BENCH_INSTINCT`。从导出副本的根目录跑，一次一个进程：

```bash
for MODE in ledger ledger-2b-bf16 ledger-2b-int8; do
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
  python results/recall-acceptance-20261216/run_acceptance.py $MODE <R-A1.json 的临时路径> $MODELS <输出目录>
done
```

- 每档写一个 `<输出目录>/<MODE>.json`，只有事实号、顺序、指针和耗时，没有句子。同一档的输出已存在时脚本会拒绝重跑。
- 任何一次召回降级，脚本会抛错退出。那一档作废：删掉临时目录，查清原因，**整档重跑**，不要拼接。
- 每档开跑前看一眼显卡；有别人的训练或推理在用就等。
- INT8 档在 Linux 上加载失败，就照实记下报错，跳过，不改 `src/`。

## 4. 交回什么

放进原工作区的 `results/recall-acceptance-20261216/runs/`：

```
runs/
  ledger.json
  ledger-2b-bf16.json
  ledger-2b-int8.json      （跳过了就放 SKIPPED.md 写报错）
  receipt.json
```

`receipt.json`：机器、驱动、Python、Torch、Transformers 版本，导出提交号，`plan.json` 里每个脚本实际算出的哈希，题集哈希，每档开始和结束时间、开跑前的显卡占用，有没有重跑、为什么。

跑完删掉 3080 上的题集副本，在 `receipt.json` 里写一句已删。

## 5. 边界

和横评任务第 7 节相同：不调云端，不改 `src/` 和默认配置，不训练，不碰日常服务，不动 `results/` 下别的文件，不提交。
